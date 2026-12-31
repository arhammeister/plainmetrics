"""Plots for group comparisons, each titled with the plainmetrics verdict.

Needs matplotlib:  pip install "plainmetrics[plots]"
"""

from __future__ import annotations

import textwrap

import numpy as np
import pandas as pd

from ._groupdata import samples_from
from ._hints import did_you_mean

_COLOURS = {True: "#1d4ed8", False: "#4b5563", None: "#4b5563"}


def _plt():
    try:
        import matplotlib.pyplot as plt
    except ImportError as err:  # pragma: no cover - depends on the environment
        raise ImportError('Plots need matplotlib: pip install "plainmetrics[plots]"') from err
    return plt


def _title(ax, result, language=None):
    if result is None:
        return
    text = result.text("verdict", language).split(" (")[0].rstrip(".")
    ax.set_title(
        textwrap.fill(f"{result.name(language)}: {text}", 60),
        fontsize=9,
        loc="left",
        color=_COLOURS.get(result.problem, "#4b5563"),
    )


def plot_groups(
    *groups,
    data=None,
    y=None,
    group=None,
    result=None,
    conf_level: float = 0.95,
    language=None,
    figsize=(7, 4.5),
):
    """Box plots with every value shown and the mean with its confidence interval, per group.

    Pass ``result=`` (for example ``pm.anova_oneway(...)``) to put its
    verdict in the title. Returns the matplotlib Figure.
    """
    from scipy import stats

    plt = _plt()
    names, samples = samples_from(groups, data, y, group, minimum=1)
    fig, ax = plt.subplots(figsize=figsize)
    ax.boxplot(samples, widths=0.5, showfliers=False)
    ax.set_xticks(range(1, len(names) + 1), names)
    rng = np.random.default_rng(0)
    for i, s in enumerate(samples, start=1):
        ax.scatter(i + rng.uniform(-0.12, 0.12, s.size), s, s=12, alpha=0.5, color="#6b7280", zorder=3)
        if s.size > 1:
            m = s.mean()
            half = stats.t.ppf(1 - (1 - conf_level) / 2, s.size - 1) * s.std(ddof=1) / np.sqrt(s.size)
            ax.errorbar(i + 0.3, m, yerr=half, fmt="D", color="#1d4ed8", capsize=4, zorder=4)
    ax.set_ylabel(y or "value")
    _title(ax, result, language)
    fig.tight_layout()
    return fig


def plot_interaction(
    data: pd.DataFrame, y: str, x: str, trace: str, *, result=None, language=None, figsize=(7, 4.5)
):
    """Interaction plot: the mean of ``y`` at each level of ``x``, one line per level of ``trace``.

    Lines that are not parallel suggest an interaction.
    """
    plt = _plt()
    for c in (y, x, trace):
        if c not in data.columns:
            raise KeyError(f"Column {c!r} is not in the data.{did_you_mean(c, data.columns)}")
    means = data.groupby([trace, x], observed=True)[y].mean().unstack(x)
    fig, ax = plt.subplots(figsize=figsize)
    for level, row in means.iterrows():
        ax.plot([str(c) for c in row.index], row.to_numpy(), marker="o", label=str(level))
    ax.set_xlabel(x)
    ax.set_ylabel(f"mean {y}")
    ax.legend(title=trace)
    _title(ax, result, language)
    fig.tight_layout()
    return fig


def plot_posthoc(result, *, figsize=(7, 4.5), language=None):
    """Each pair's difference with its confidence interval (for post-hoc methods that give intervals),
    or its adjusted p-value on a log scale otherwise."""
    plt = _plt()
    table = getattr(result, "table", None)
    if table is None or "p_adj" not in table:
        raise ValueError("plot_posthoc() needs the result of pm.posthoc(), pm.posthoc_blocks() or similar.")
    labels = [f"{a} vs {b}" for a, b in zip(table["group1"], table["group2"], strict=True)]
    fig, ax = plt.subplots(figsize=figsize)
    pos = np.arange(len(labels))
    sig = table["p_adj"] < (result.alpha or 0.05)
    colours = ["#1d4ed8" if s else "#9ca3af" for s in sig]
    if "ci_low" in table and table["ci_low"].notna().all():
        d = table["difference"].to_numpy()
        ax.errorbar(
            d, pos, xerr=[d - table["ci_low"], table["ci_high"] - d], fmt="none", ecolor=colours, capsize=3
        )
        ax.scatter(d, pos, color=colours, zorder=3)
        ax.axvline(0, color="#6b7280", lw=1, ls="--")
        ax.set_xlabel("difference")
    else:
        ax.scatter(table["p_adj"].clip(lower=1e-16), pos, color=colours)
        ax.axvline(result.alpha or 0.05, color="#6b7280", lw=1, ls="--")
        ax.set_xscale("log")
        ax.set_xlabel("adjusted p-value")
    ax.set_yticks(pos, labels)
    _title(ax, result, language)
    fig.tight_layout()
    return fig
