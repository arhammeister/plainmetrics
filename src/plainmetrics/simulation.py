"""Monte Carlo simulation and tornado (one-at-a-time sensitivity) charts (added in 0.5.0).

- :func:`monte_carlo` - feed uncertain inputs (normal, triangular, PERT,
  uniform, lognormal, discrete, ...) through your own formula many times and
  read the spread of the answer: mean, percentiles (P10, P50, P90),
  chance of beating a target, and which inputs matter most.
- :func:`tornado` - swing each input from low to high, one at a time, and rank
  how much the answer moves.
- :func:`draw` - random draws from one of the distributions, for your own use.

Other plainmetrics tools (project schedules, cost risk, reliability) reuse
:func:`monte_carlo` and :func:`draw`. References: Vose, *Risk Analysis* (3rd
ed., 2008); Law, *Simulation Modeling and Analysis* (5th ed., 2015); PERT
as Malcolm et al. (1959) with the beta shape of Vose (2008).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ._msgresult import M
from ._ops_core import OpsReport, Section, fmt, ops_report, positive

__all__ = ["monte_carlo", "tornado", "draw"]

_MAX_DRAWS = 2_000_000


def draw(spec: Any, n: int, rng: np.random.Generator | None = None) -> np.ndarray:
    """``n`` random values from a distribution written as a tuple.

    Supported: a plain number (constant); ``("normal", mean, sd)``;
    ``("uniform", low, high)``; ``("triangular", low, mode, high)``;
    ``("pert", low, most_likely, high)``; ``("lognormal", mean, sd)`` (of the
    values, not their logs); ``("exponential", mean)``; ``("poisson", mean)``;
    ``("binomial", n, p)``; ``("weibull", shape, scale)``;
    ``("discrete", [values], [probabilities])``; ``("empirical", [past values])``
    (resampled).
    """
    g = rng or np.random.default_rng()
    if isinstance(spec, (int, float, np.integer, np.floating)) and not isinstance(spec, bool):
        return np.full(n, float(spec))
    if not isinstance(spec, (tuple, list)) or not spec or not isinstance(spec[0], str):
        raise ValueError(f"Write a distribution as a tuple such as ('normal', 100, 15); got {spec!r}.")
    kind = spec[0].lower()
    args = spec[1:]

    def need(k: int) -> None:
        if len(args) != k:
            raise ValueError(f"{kind} needs {k} numbers; got {len(args)}: {spec!r}.")

    if kind == "normal":
        need(2)
        return g.normal(float(args[0]), positive(args[1], "sd", allow_zero=True), n)
    if kind == "uniform":
        need(2)
        lo, hi = float(args[0]), float(args[1])
        if hi < lo:
            raise ValueError("uniform: high must be at least low.")
        return g.uniform(lo, hi, n)
    if kind in ("triangular", "pert"):
        need(3)
        a, m, b = (float(v) for v in args)
        if not a <= m <= b or a == b:
            raise ValueError(f"{kind}: need low <= most likely <= high, with low < high.")
        if kind == "triangular":
            return g.triangular(a, m, b, n)
        al = 1 + 4 * (m - a) / (b - a)
        be = 1 + 4 * (b - m) / (b - a)
        return a + (b - a) * g.beta(al, be, n)
    if kind == "lognormal":
        need(2)
        mean, sd = positive(args[0], "mean"), positive(args[1], "sd")
        s2 = np.log(1 + (sd / mean) ** 2)
        return g.lognormal(np.log(mean) - s2 / 2, np.sqrt(s2), n)
    if kind == "exponential":
        need(1)
        return g.exponential(positive(args[0], "mean"), n)
    if kind == "poisson":
        need(1)
        return g.poisson(positive(args[0], "mean", allow_zero=True), n).astype(float)
    if kind == "binomial":
        need(2)
        return g.binomial(int(args[0]), float(args[1]), n).astype(float)
    if kind == "weibull":
        need(2)
        return positive(args[1], "scale") * g.weibull(positive(args[0], "shape"), n)
    if kind == "discrete":
        need(2)
        vals = np.asarray(args[0], dtype=float)
        p = np.asarray(args[1], dtype=float)
        if vals.shape != p.shape or (p < 0).any() or not np.isclose(p.sum(), 1):
            raise ValueError(
                "discrete: give values and probabilities of the same length; probabilities add to 1."
            )
        return g.choice(vals, size=n, p=p)
    if kind == "empirical":
        need(1)
        vals = np.asarray(args[0], dtype=float)
        if vals.size < 2 or not np.all(np.isfinite(vals)):
            raise ValueError("empirical: give at least 2 past values.")
        return g.choice(vals, size=n, replace=True)
    raise ValueError(
        f"Unknown distribution {kind!r}. Use normal, uniform, triangular, pert, lognormal, exponential, poisson, "
        "binomial, weibull, discrete or empirical."
    )


def _evaluate(model: Callable[..., Any], arrays: Mapping[str, np.ndarray], n: int) -> np.ndarray:
    try:
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.asarray(model(**arrays), dtype=float)
    except (TypeError, ValueError):
        out = np.empty(0)
    if out.shape == (n,):
        return out
    if out.size == 1 and n == 1:
        return out.reshape(1)
    # The formula is not vectorised: run it once per draw.
    return np.array([float(model(**{k: v[i] for k, v in arrays.items()})) for i in range(n)])


def monte_carlo(
    model: Callable[..., Any],
    inputs: Mapping[str, Any],
    n: int = 10_000,
    seed: int | None = 12345,
    target: float | None = None,
    percentiles: Sequence[float] = (5, 10, 50, 80, 90, 95),
) -> OpsReport:
    """Monte Carlo simulation of any formula with uncertain inputs.

    Parameters
    ----------
    model : function
        Takes the inputs as keyword arguments and returns the result, for
        example ``lambda price, volume, cost: (price - cost) * volume``. It may
        work on whole arrays (fast) or on single numbers (slower).
    inputs : dict
        Each input's distribution (see :func:`draw`), or a fixed number.
    n : int, default 10,000
        Number of simulation runs.
    seed : int or None, default 12345
        Random seed, so the same call gives the same answer. Use None for a fresh run.
    target : float, optional
        Report the chance the result is above and below this value.
    percentiles : list, default (5, 10, 50, 80, 90, 95)

    Returns
    -------
    OpsReport
        ``values`` has "mean", "sd", "percentiles" (dict), "p_above" and
        "p_below" (with ``target``) and "standard_error"; ``tables["sensitivity"]``
        ranks inputs by Spearman rank correlation with the result;
        ``fitted`` holds the simulated results and inputs as a DataFrame.
    """
    if not callable(model):
        raise TypeError("model must be a function of the inputs, for example lambda a, b: a * b.")
    if not isinstance(inputs, Mapping) or not inputs:
        raise ValueError("inputs must be a dict of input names and distributions.")
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or not 10 <= n <= _MAX_DRAWS:
        raise ValueError(f"n must be a whole number from 10 to {_MAX_DRAWS:,}.")
    rng = np.random.default_rng(seed)
    arrays = {str(k): draw(v, int(n), rng) for k, v in inputs.items()}
    y = _evaluate(model, arrays, int(n))
    if not np.all(np.isfinite(y)):
        bad = int((~np.isfinite(y)).sum())
        raise ValueError(f"The formula gave {bad} missing or infinite results; check for division by zero.")
    pcts = {float(p): float(np.percentile(y, p)) for p in percentiles}
    mean, sd = float(y.mean()), float(y.std(ddof=1))
    se = sd / np.sqrt(n)
    sens_rows = []
    for k, x in arrays.items():
        if np.ptp(x) == 0 or np.ptp(y) == 0:
            continue
        rho = float(stats.spearmanr(x, y)[0])
        sens_rows.append({"input": k, "rank_correlation": rho, "share_of_variance": rho**2})
    sens = pd.DataFrame(sens_rows, columns=["input", "rank_correlation", "share_of_variance"])
    if len(sens):
        tot = sens["share_of_variance"].sum()
        sens["share_of_variance"] = sens["share_of_variance"] / tot if tot > 0 else 0.0
        sens = sens.reindex(sens["rank_correlation"].abs().sort_values(ascending=False).index).reset_index(
            drop=True
        )
    ptab = pd.DataFrame({"percentile": [f"P{p:g}" for p in pcts], "value": list(pcts.values())})
    lines = [
        M(
            "Average result {m} (standard deviation {s}) from {n} runs.",
            "Hasil rata-rata {m} (simpangan baku {s}) dari {n} kali simulasi.",
            m=fmt(mean, 3),
            s=fmt(sd, 3),
            n=f"{int(n):,}",
        )
    ]
    if 10.0 in pcts and 90.0 in pcts:
        lines.append(
            M(
                "80% of runs fall between {a} (P10) and {b} (P90); the median (P50) is {c}.",
                "80% simulasi berada antara {a} (P10) dan {b} (P90); median (P50) adalah {c}.",
                a=fmt(pcts[10.0], 3),
                b=fmt(pcts[90.0], 3),
                c=fmt(float(np.median(y)), 3),
            )
        )
    p_above = p_below = None
    if target is not None:
        tv = float(target)
        p_above = float((y > tv).mean())
        p_below = float((y < tv).mean())
        lines.append(
            M(
                "Chance the result is above {t}: {a}%; below: {b}%.",
                "Peluang hasil di atas {t}: {a}%; di bawah: {b}%.",
                t=fmt(tv, 3),
                a=fmt(100 * p_above, 1),
                b=fmt(100 * p_below, 1),
            )
        )
    if len(sens):
        lines.append(
            M(
                "The input that moves the result most is {k} (rank correlation {r}). Reduce its uncertainty first.",
                "Input yang paling menggerakkan hasil adalah {k} (korelasi peringkat {r}). Kurangi ketidakpastiannya lebih dulu.",
                k=str(sens["input"].iloc[0]),
                r=fmt(float(sens["rank_correlation"].iloc[0]), 2),
            )
        )
    lines.append(
        M(
            "Simulation error of the mean is about {se}; more runs make it smaller.",
            "Galat simulasi untuk rata-rata sekitar {se}; makin banyak simulasi makin kecil.",
            se=fmt(se, 4),
        )
    )
    sims = pd.DataFrame({**arrays, "result": y})

    def plot(ax: Any, language: str) -> None:
        ax.hist(y, bins=50, color="#9fc5e8", edgecolor="white")
        for p in (10.0, 50.0, 90.0):
            if p in pcts:
                ax.axvline(pcts[p], color="#b45309", linestyle="--")
        ax.set_title("Hasil simulasi Monte Carlo" if language == "id" else "Monte Carlo results")

    return ops_report(
        method=("Monte Carlo simulation", "Simulasi Monte Carlo"),
        about=(
            "Runs your formula thousands of times with random input values, to show the range of results you could get.",
            "Menjalankan rumus Anda ribuan kali dengan nilai input acak, untuk menunjukkan rentang hasil yang mungkin terjadi.",
        ),
        sections=[
            Section(
                ("Results", "Hasil"),
                list(lines),
                table=ptab,
                table_id_columns={"percentile": "persentil", "value": "nilai"},
                digits=3,
            ),
            Section(
                ("Which inputs matter", "Input yang berpengaruh"),
                [],
                table=sens if len(sens) else None,
                table_id_columns={
                    "input": "input",
                    "rank_correlation": "korelasi_peringkat",
                    "share_of_variance": "porsi_varians",
                },
                digits=3,
            ),
        ],
        values={
            "mean": mean,
            "sd": sd,
            "standard_error": se,
            "percentiles": pcts,
            "p_above": p_above,
            "p_below": p_below,
            "n": int(n),
            "seed": seed,
        },
        tables={"percentiles": ptab, "sensitivity": sens},
        plotter=plot,
        fitted=sims,
    )


def tornado(
    model: Callable[..., Any], base: Mapping[str, float], low: Mapping[str, float], high: Mapping[str, float]
) -> OpsReport:
    """Tornado (one-at-a-time) sensitivity: which input swings the result the most?

    Parameters
    ----------
    model : function
        Takes the inputs as keyword arguments and returns a number.
    base : dict
        Best-guess value of every input.
    low, high : dict
        Low and high values of the inputs to test (others stay at base).
    """
    if not callable(model):
        raise TypeError("model must be a function of the inputs.")
    b = {str(k): float(v) for k, v in base.items()}
    y0 = float(model(**b))
    rows = []
    for k in low:
        if str(k) not in b or k not in high:
            raise ValueError(f"Input {k!r} needs a base, low and high value.")
        lo_in, hi_in = dict(b), dict(b)
        lo_in[str(k)] = float(low[k])
        hi_in[str(k)] = float(high[k])
        y_lo, y_hi = float(model(**lo_in)), float(model(**hi_in))
        rows.append(
            {
                "input": str(k),
                "low_input": float(low[k]),
                "high_input": float(high[k]),
                "result_at_low": y_lo,
                "result_at_high": y_hi,
                "swing": abs(y_hi - y_lo),
            }
        )
    if not rows:
        raise ValueError("Give at least one input in low and high.")
    tab = pd.DataFrame(rows).sort_values("swing", ascending=False).reset_index(drop=True)
    lines = [
        M("Base result: {y}.", "Hasil dasar: {y}.", y=fmt(y0, 3)),
        M(
            "{k} swings the result the most ({s}); {k2} the least ({s2}).",
            "{k} paling menggerakkan hasil ({s}); {k2} paling sedikit ({s2}).",
            k=str(tab["input"].iloc[0]),
            s=fmt(float(tab["swing"].iloc[0]), 3),
            k2=str(tab["input"].iloc[-1]),
            s2=fmt(float(tab["swing"].iloc[-1]), 3),
        ),
    ]

    def plot(ax: Any, language: str) -> None:
        t = tab.iloc[::-1]
        ax.barh(t["input"], t["result_at_high"] - y0, left=y0, color="#1f4e79")
        ax.barh(t["input"], t["result_at_low"] - y0, left=y0, color="#b45309")
        ax.axvline(y0, color="black")
        ax.set_title("Diagram tornado" if language == "id" else "Tornado chart")

    return ops_report(
        method=("Tornado sensitivity analysis", "Analisis sensitivitas tornado"),
        about=(
            "Moves each input from low to high on its own and ranks how much the result changes.",
            "Menggeser setiap input dari rendah ke tinggi satu per satu dan mengurutkan seberapa besar hasil berubah.",
        ),
        sections=[
            Section(
                ("Swings", "Ayunan"),
                list(lines),
                table=tab,
                table_id_columns={"input": "input", "swing": "ayunan"},
                digits=3,
            )
        ],
        values={"base": y0, "order": tab["input"].tolist()},
        tables={"tornado": tab},
        plotter=plot,
    )
