"""Plots for conjoint analysis (matplotlib is imported only when a plot is drawn)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _plt() -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError as err:  # pragma: no cover - depends on the environment
        raise ImportError("Plots need matplotlib: pip install matplotlib") from err
    return plt


def plot_partworths(partworths: pd.DataFrame, attributes: list[str]) -> Any:
    """One bar chart per attribute: the part-worth of each level, with confidence intervals when known."""
    plt = _plt()
    n = len(attributes)
    ncol = min(n, 3)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.2 * nrow), squeeze=False)
    for i, a in enumerate(attributes):
        ax = axes[i // ncol][i % ncol]
        sub = partworths[partworths.attribute == a]
        vals = sub.part_worth.to_numpy(dtype=float)
        err = None
        if "se" in sub and np.isfinite(sub.se.to_numpy(dtype=float)).any():
            lo = (sub.part_worth - sub.ci_low).to_numpy(dtype=float)
            hi = (sub.ci_high - sub.part_worth).to_numpy(dtype=float)
            err = np.vstack([np.nan_to_num(lo), np.nan_to_num(hi)])
        colors = ["#2a7ab9" if v >= 0 else "#d9822b" for v in vals]
        ax.bar([str(v) for v in sub.level], vals, color=colors, yerr=err, capsize=3)
        ax.axhline(0, color="#555555", linewidth=0.8)
        ax.set_title(str(a))
        ax.set_ylabel("part-worth")
    for j in range(n, nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    fig.tight_layout()
    return fig


def plot_importance(importance: pd.DataFrame, ax: Any = None) -> Any:
    """Horizontal bar chart of attribute importance (%)."""
    plt = _plt()
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 0.5 * len(importance) + 1.5))
    col = (
        "average"
        if "average" in importance and importance["average"].notna().any()
        else importance.columns[-1]
    )
    s = importance[col].sort_values()
    ax.barh([str(i) for i in s.index], s.to_numpy(dtype=float), color="#2a7ab9")
    for y, v in enumerate(s.to_numpy(dtype=float)):
        ax.text(v, y, f" {v:.1f}%", va="center")
    ax.set_xlabel("importance (%)")
    ax.set_xlim(0, max(100.0, float(s.max()) * 1.15))
    ax.set_title("Attribute importance")
    return ax


def plot_fit_hist(respondent_fit: pd.DataFrame, ax: Any = None) -> Any:
    """Histogram of each respondent's R2."""
    plt = _plt()
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 3.5))
    r2 = respondent_fit.r2.dropna().to_numpy(dtype=float)
    ax.hist(r2, bins=min(20, max(5, len(r2) // 5)), range=(0, 1), color="#2a7ab9", edgecolor="white")
    ax.set_xlabel("R2 of each respondent's model")
    ax.set_ylabel("respondents")
    ax.set_title("How well each person's ratings fit")
    return ax


def plot_wtp(wtp: pd.DataFrame, ax: Any = None) -> Any:
    """Willingness to pay with confidence intervals."""
    plt = _plt()
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 0.5 * len(wtp) + 1.5))
    y = np.arange(len(wtp))
    vals = wtp.wtp.to_numpy(dtype=float)
    err = np.vstack([vals - wtp.ci_low.to_numpy(dtype=float), wtp.ci_high.to_numpy(dtype=float) - vals])
    ax.errorbar(vals, y, xerr=err, fmt="o", color="#2a7ab9", capsize=3)
    ax.axvline(0, color="#555555", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(wtp.term.tolist())
    ax.set_xlabel("willingness to pay")
    ax.set_title("Willingness to pay")
    return ax


def plot_shares(sim: Any, rule: str | None = None, ax: Any = None) -> Any:
    """Bar chart of simulated shares."""
    plt = _plt()
    rules = [rule] if rule else list(sim.rules)
    for r in rules:
        if r not in sim.shares:
            raise ValueError(f"rule {r!r} was not simulated; simulated: {', '.join(sim.rules)}.")
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 3.8))
    names = [str(i) for i in sim.shares.index]
    x = np.arange(len(names))
    width = 0.8 / len(rules)
    for i, r in enumerate(rules):
        vals = sim.shares[r].to_numpy(dtype=float)
        err = None
        if r == "logit" and "logit_ci_low" in sim.shares:
            err = np.vstack(
                [
                    vals - sim.shares.logit_ci_low.to_numpy(dtype=float),
                    sim.shares.logit_ci_high.to_numpy(dtype=float) - vals,
                ]
            )
        ax.bar(x + i * width - 0.4 + width / 2, np.nan_to_num(vals), width, label=r, yerr=err, capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("share (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Market simulation")
    ax.legend()
    return ax
