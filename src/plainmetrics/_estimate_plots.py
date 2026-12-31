"""Plots for the estimators added in 0.4.0. Needs matplotlib: pip install "plainmetrics[plots]"."""

from __future__ import annotations

import numpy as np


def _plt():
    try:
        import matplotlib.pyplot as plt
    except ImportError as err:  # pragma: no cover - depends on the environment
        raise ImportError('Plots need matplotlib. Install it with: pip install "plainmetrics[plots]"') from err
    return plt


def plot_report(report, ax=None):
    """Draw the picture that suits an :class:`EstimateReport` and return the matplotlib Figure."""
    kind = report.plot_data.get("kind")
    draw = {"km": _km, "zph": _zph, "event_study": _event_study, "balance": _balance}.get(kind)
    if draw is None:
        raise ValueError(f"There is no plot for this kind of result ({report.model}).")
    plt = _plt()
    if kind == "zph":
        return draw(report, plt)
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4.5))
    else:
        fig = ax.figure
    draw(report, ax)
    fig.tight_layout()
    return fig


def _km(report, ax):
    life = report.tables["survival"]
    for name, tab in life.groupby("group", sort=True):
        t = np.r_[0.0, tab.time.to_numpy()]
        s = np.r_[1.0, tab.survival.to_numpy()]
        line = ax.step(t, s, where="post", label=str(name))[0]
        lo = np.r_[1.0, tab.low.to_numpy()]
        hi = np.r_[1.0, tab.high.to_numpy()]
        ax.fill_between(t, lo, hi, step="post", alpha=0.15, color=line.get_color())
        cens = tab[tab.censored > 0]
        ax.plot(cens.time, cens.survival, "|", color=line.get_color(), markersize=8)
    ax.axhline(0.5, color="#9ca3af", lw=0.8, ls=":")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(report.plot_data.get("time", "time"))
    ax.set_ylabel("Share still event-free")
    ax.set_title("Kaplan-Meier survival curves (ticks: censored)", fontsize=10, loc="left")
    if life.group.nunique() > 1:
        ax.legend(frameon=False)


def _zph(report, plt):
    rows = [r for r in report.results if r.key == "proportional_hazards" and "residuals" in r.details]
    if not rows:
        raise ValueError("No proportional hazards check to plot; fit with checks=True.")
    panels = []
    for r in rows:
        res = r.details["residuals"]
        for name, vals in res.items():
            if name in ("time", "g"):
                continue
            panels.append((name, np.asarray(res["g"]), np.asarray(vals), r))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.4), squeeze=False)
    for ax, (name, g, v, r) in zip(axes[0], panels, strict=True):
        order = np.argsort(g)
        ax.plot(g, v, "o", ms=3, alpha=0.4, color="#4b5563")
        try:
            from statsmodels.nonparametric.smoothers_lowess import lowess

            sm = lowess(v[order], g[order], frac=0.6)
            ax.plot(sm[:, 0], sm[:, 1], color="#b45309" if r.problem else "#047857", lw=2)
        except Exception:  # noqa: BLE001 - the smooth line is optional
            pass
        ax.set_title(f"{name}: {'drifts' if r.problem else 'steady'}", fontsize=9, loc="left")
        ax.set_xlabel("time (Kaplan-Meier scale)")
        ax.set_ylabel("effect over time (beta(t))")
    fig.tight_layout()
    return fig


def _event_study(report, ax):
    tab = report.tables["event_study"].dropna(subset=["estimate"])
    ref = report.plot_data.get("reference", -1)
    ax.axhline(0, color="#9ca3af", lw=0.8)
    ax.axvline(ref + 0.5, color="#9ca3af", lw=0.8, ls=":")
    ax.errorbar(tab.period, tab.estimate, yerr=[tab.estimate - tab.low, tab.high - tab.estimate], fmt="o", capsize=3)
    ax.set_xlabel("Periods relative to the start of treatment")
    ax.set_ylabel("Effect (with confidence interval)")
    ax.set_title("Event study: before (left of the dotted line) should be near 0", fontsize=10, loc="left")


def _balance(report, ax):
    bal = report.tables["balance"]
    y = np.arange(len(bal))
    ax.axvline(0.1, color="#9ca3af", ls=":", lw=0.8)
    ax.axvline(-0.1, color="#9ca3af", ls=":", lw=0.8)
    ax.plot(bal.smd_before, y, "o", mfc="none", label="before")
    ax.plot(bal.smd_after, y, "o", label="after")
    ax.set_yticks(y, bal.covariate)
    ax.set_xlabel("Standardised mean difference (aim: between -0.1 and 0.1)")
    ax.set_title("Covariate balance (love plot)", fontsize=10, loc="left")
    ax.legend(frameon=False)
