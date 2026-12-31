"""Bayesian regression in plain English: can the samples be trusted, and what
do they say?

Works on the posterior samples of any Bayesian model, for example from PyMC
or Bambi, passed as an ArviZ ``InferenceData`` (ArviZ 0.x) or ``DataTree``
(ArviZ 1.x). A plain dict of arrays shaped (chain, draw) or
(chain, draw, ...) also works for the convergence checks.

The convergence diagnostics (R-hat, effective sample size, divergences,
E-BFMI, tree depth) are computed here with NumPy, following Vehtari et al.
(2021) and the Stan reference manual, and are tested against ArviZ.
ArviZ itself is only needed for :func:`loo`. Install it with
``pip install "plainmetrics[bayes]"``.

>>> import plainmetrics as pm
>>> print(pm.bayes.diagnose(idata))   # doctest: +SKIP
>>> print(pm.explain(idata))          # doctest: +SKIP
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy import stats

from ._model_report import Coefficient, ModelReport
from ._result import Report, Result, format_number

__all__ = [
    "rhat",
    "ess",
    "divergences",
    "energy",
    "tree_depth",
    "ppc",
    "loo",
    "diagnose",
    "explain",
]

_SKIP_VARS_SUFFIX = ("_log__", "_interval__", "_logodds__", "_circular__", "_lowerbound__", "_upperbound__")

# ---------------------------------------------------------------------------
# Reading the input
# ---------------------------------------------------------------------------


def _is_inference_data(obj) -> bool:
    cls = type(obj).__name__
    if cls == "InferenceData":
        return True
    if cls == "DataTree":
        try:
            return "posterior" in obj.children
        except Exception:
            return False
    return False


def _group(obj, name):
    """Return a mapping {var: ndarray} for one group, or None if absent."""
    if isinstance(obj, dict):
        if name == "posterior":
            if "posterior" in obj and isinstance(obj["posterior"], dict):
                return {k: np.asarray(v) for k, v in obj["posterior"].items()}
            return {k: np.asarray(v) for k, v in obj.items() if not isinstance(v, dict)}
        sub = obj.get(name)
        return None if sub is None else {k: np.asarray(v) for k, v in sub.items()}
    cls = type(obj).__name__
    ds = None
    if cls == "InferenceData":
        ds = getattr(obj, name, None)
    elif cls == "DataTree":
        if name in obj.children:
            node = obj[name]
            ds = node.to_dataset() if hasattr(node, "to_dataset") else node.ds
    else:
        raise TypeError(
            "Expected Bayesian results: an ArviZ InferenceData or DataTree (what PyMC's pm.sample() "
            "and Bambi's model.fit() return), or a dict of arrays shaped (chain, draw)."
        )
    if ds is None:
        return None
    out = {}
    for k in ds.data_vars:
        da = ds[k]
        out[str(k)] = (da, np.asarray(da.values))
    return out


def _posterior_arrays(obj, var_names=None):
    """List of (label, array(chain, draw)) for every scalar quantity in the posterior."""
    post = _group(obj, "posterior")
    if not post:
        raise ValueError("No posterior samples found. Pass the result of sampling, not the model.")
    items = []
    for name, val in post.items():
        if var_names is not None and name not in var_names:
            continue
        if var_names is None and name.endswith(_SKIP_VARS_SUFFIX):
            continue
        da, arr = val if isinstance(val, tuple) else (None, val)
        arr = np.asarray(arr, dtype=float)
        if arr.ndim < 2:
            raise ValueError(
                f"Samples for {name!r} must have at least two dimensions (chain, draw); got shape {arr.shape}."
            )
        if arr.ndim == 2:
            items.append((name, arr))
            continue
        extra = arr.shape[2:]
        coords: list[Any] | None = None
        if da is not None:
            dims = list(da.dims)[2:]
            try:
                coords = [list(np.asarray(da.coords[d].values)) if d in da.coords else None for d in dims]
            except Exception:
                coords = None
        for idx in np.ndindex(*extra):
            if coords and all(c is not None for c in coords):
                lab = ", ".join(str(coords[i][j]) for i, j in enumerate(idx))
            else:
                lab = ", ".join(str(j) for j in idx)
            items.append((f"{name}[{lab}]", arr[(slice(None), slice(None)) + idx]))
    if var_names is not None and not items:
        raise ValueError(f"None of {list(var_names)} were found in the posterior.")
    return items


def _sample_stat(obj, *names):
    ss = _group(obj, "sample_stats")
    if not ss:
        return None
    for n in names:
        if n in ss:
            val = ss[n]
            return np.asarray(val[1] if isinstance(val, tuple) else val)
    return None


# ---------------------------------------------------------------------------
# The numbers (NumPy implementations, checked against ArviZ in the tests)
# ---------------------------------------------------------------------------


def _split(x):
    """Split each chain in half: (chains, draws) -> (2*chains, draws//2)."""
    n = x.shape[1] // 2
    return np.concatenate([x[:, :n], x[:, x.shape[1] - n :]], axis=0)


def _z_scale(x):
    """Rank-normalise all draws (Vehtari et al. 2021, eq. 14)."""
    flat = x.ravel()
    r = stats.rankdata(flat, method="average")
    z = stats.norm.ppf((r - 3 / 8) / (flat.size + 1 / 4))
    return z.reshape(x.shape)


def _rhat_basic(x):
    m, n = x.shape
    chain_mean = x.mean(axis=1)
    chain_var = x.var(axis=1, ddof=1)
    b = n * chain_mean.var(ddof=1)
    w = chain_var.mean()
    if w == 0:
        return np.nan
    var_hat = (n - 1) / n * w + b / n
    return float(np.sqrt(var_hat / w))


def _rhat(x):
    """Rank-normalised split R-hat, the larger of bulk and folded (tail) R-hat."""
    x = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(x)) or np.ptp(x) == 0:
        return np.nan
    s = _split(x)
    bulk = _rhat_basic(_z_scale(s))
    tail = _rhat_basic(_z_scale(np.abs(s - np.median(s))))
    return float(max(bulk, tail))


def _autocov(x):
    """Autocovariance of one chain by FFT (biased estimator, as in Stan)."""
    n = x.size
    x = x - x.mean()
    size = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(x, size)
    acov = np.fft.irfft(f * np.conj(f), size)[:n] / n
    return acov


def _ess_basic(x):
    """Effective sample size of (chains, draws) samples.

    Geyer's initial positive monotone sequence estimator, written to follow
    the Stan reference implementation (and ArviZ) step by step.
    """
    m, n = x.shape
    if n < 4:
        return np.nan
    acov = np.array([_autocov(c) for c in x])
    chain_mean = x.mean(axis=1)
    mean_var = acov[:, 0].mean() * n / (n - 1.0)
    var_plus = mean_var * (n - 1.0) / n + (chain_mean.var(ddof=1) if m > 1 else 0.0)
    if var_plus == 0:
        return np.nan
    rho = np.zeros(n)
    rho_even = 1.0
    rho[0] = rho_even
    rho_odd = 1.0 - (mean_var - acov[:, 1].mean()) / var_plus
    rho[1] = rho_odd
    t = 1
    while t < n - 3 and (rho_even + rho_odd) > 0.0:
        rho_even = 1.0 - (mean_var - acov[:, t + 1].mean()) / var_plus
        rho_odd = 1.0 - (mean_var - acov[:, t + 2].mean()) / var_plus
        if (rho_even + rho_odd) >= 0:
            rho[t + 1] = rho_even
            rho[t + 2] = rho_odd
        t += 2
    max_t = t - 2
    if rho_even > 0:
        rho[max_t + 1] = rho_even
    pair_end = max(max_t + 1, 0)
    pairs = rho[:pair_end:2] + rho[1:pair_end:2]
    total, previous = 0.0, np.inf
    for pair in pairs:
        if not pair >= 0:
            break
        previous = min(previous, pair)
        total += previous
    tau = -1.0 + 2.0 * total + rho[max_t + 1 : max_t + 2].sum()
    tau = max(tau, 1.0 / np.log10(m * n))
    return float(m * n / tau)


def _ess(x, method="bulk"):
    x = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(x)) or np.ptp(x) == 0:
        return np.nan
    s = _split(x)
    if method == "bulk":
        return _ess_basic(_z_scale(s))
    if method == "tail":
        lo, hi = np.quantile(s, [0.05, 0.95])
        e_lo = _ess_basic(_z_scale((s <= lo).astype(float)))
        e_hi = _ess_basic(_z_scale((s <= hi).astype(float)))
        return float(min(e_lo, e_hi))
    raise ValueError("method must be 'bulk' or 'tail'.")


def _hdi(samples, prob):
    """Narrowest interval holding ``prob`` of the draws."""
    x = np.sort(np.asarray(samples, dtype=float).ravel())
    n = x.size
    k = int(np.floor(prob * n))
    if k < 1 or k >= n:
        return float(x[0]), float(x[-1])
    widths = x[k:] - x[: n - k]
    i = int(np.argmin(widths))
    return float(x[i]), float(x[i + k])


def _ebfmi(energy):
    """E-BFMI for each chain (Betancourt, 2016)."""
    e = np.atleast_2d(np.asarray(energy, dtype=float))
    num = np.sum(np.diff(e, axis=1) ** 2, axis=1)
    den = np.sum((e - e.mean(axis=1, keepdims=True)) ** 2, axis=1)
    return num / den


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

_CONVERGENCE_NEXT = (
    "Run more draws (for example draws=2000, tune=2000) and check again. If R-hat stays high, look at "
    "the trace plots of the listed parameters; the model may have a problem such as a weak prior on a "
    "scale parameter or two parameters that explain the same thing."
)


def _list_worst(pairs, k=3, digits=3):
    return ", ".join(f"{n} ({format_number(v, digits)})" for n, v in pairs[:k])


def rhat(idata, threshold: float = 1.01, var_names=None) -> Result:
    """R-hat: did the chains agree on the same answer?

    Parameters
    ----------
    idata : InferenceData, DataTree or dict of (chain, draw) arrays
    threshold : float, default 1.01
        The current recommendation (Vehtari et al., 2021). Older texts use 1.1.
    var_names : list of str, optional

    Returns
    -------
    Result
        ``details["rhat"]`` maps each parameter to its R-hat.

    Notes
    -----
    Rank-normalised split R-hat: the larger of the bulk and the folded
    (tail) version, as recommended by Vehtari et al. (2021).
    """
    items = _posterior_arrays(idata, var_names)
    values = {n: _rhat(a) for n, a in items}
    n_chains = items[0][1].shape[0]
    finite = {k: v for k, v in values.items() if np.isfinite(v)}
    if not finite:
        raise ValueError("R-hat could not be computed: the samples are constant or contain NaN.")
    worst = sorted(finite.items(), key=lambda kv: -kv[1])
    bad = [(k, v) for k, v in worst if v > threshold]
    top = worst[0][1]
    note = ""
    if n_chains < 2:
        note = " With one chain, R-hat compares the two halves of that chain; four chains are recommended."
    if bad:
        verdict = (
            f"The chains have not settled on the same answer for {len(bad)} parameter"
            f"{'s' if len(bad) != 1 else ''}: {_list_worst(bad)}. R-hat should be below {threshold:g}."
        )
        meaning = (
            "Different chains, or different halves of a chain, give different pictures of these "
            "parameters. Until they agree, the estimates and intervals are not reliable." + note
        )
        next_step = _CONVERGENCE_NEXT
    else:
        verdict = (
            f"The chains agree. Every R-hat is at or below {threshold:g} (highest {format_number(top, 3)})."
        )
        meaning = (
            "Independent chains ended up describing the same posterior, a key sign that sampling worked."
            + note
        )
        next_step = "No change needed for this issue."
    return Result(
        test="R-hat (chain convergence)",
        checks=(
            "Whether the separate sampling runs (chains) agree with each other. If they do, R-hat is close "
            "to 1. Values above 1.01 mean the chains still disagree."
        ),
        statistic=top,
        p_value=None,
        alpha=None,
        problem=bool(bad),
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        details={"rhat": values, "threshold": threshold, "chains": n_chains},
        statistic_name="highest R-hat",
        key="rhat",
        outcome="problem" if bad else "ok",
    )


def ess(idata, per_chain: float = 100.0, var_names=None) -> Result:
    """Effective sample size: are there enough independent draws?

    Parameters
    ----------
    idata : InferenceData, DataTree or dict of (chain, draw) arrays
    per_chain : float, default 100
        Minimum effective draws per chain for both bulk and tail ESS. With 4
        chains that means 400, the recommendation of Vehtari et al. (2021).
    var_names : list of str, optional

    Returns
    -------
    Result
        ``details["bulk"]`` and ``details["tail"]`` map parameters to ESS.
    """
    items = _posterior_arrays(idata, var_names)
    n_chains, n_draws = items[0][1].shape[:2]
    need = per_chain * n_chains
    bulk = {n: _ess(a, "bulk") for n, a in items}
    tail = {n: _ess(a, "tail") for n, a in items}
    low = {}
    for n in bulk:
        v = np.nanmin([bulk[n], tail[n]])
        if np.isfinite(v):
            low[n] = float(v)
    if not low:
        raise ValueError("ESS could not be computed: the samples are constant or contain NaN.")
    worst = sorted(low.items(), key=lambda kv: kv[1])
    bad = [(k, v) for k, v in worst if v < need]
    lowest = worst[0][1]
    total = n_chains * n_draws
    if bad:
        verdict = (
            f"Too few independent draws for {len(bad)} parameter{'s' if len(bad) != 1 else ''}: "
            f"{_list_worst(bad, digits=0)}. Aim for at least {format_number(need, 0)}."
        )
        meaning = (
            f"Your {format_number(total, 0)} draws are strongly linked to each other, so they carry the "
            "information of far fewer. Means may be fine, but interval ends and tail probabilities are "
            "shaky."
        )
        next_step = (
            "Run more draws. If the effective size stays a small share of the draws, the sampler is "
            "struggling; reparameterising the model (for example a non-centred hierarchical model) "
            "often helps."
        )
    else:
        verdict = (
            f"Enough independent draws: the lowest effective sample size is {format_number(lowest, 0)}, "
            f"above the {format_number(need, 0)} needed."
        )
        meaning = "The draws carry enough information for stable estimates of means and 94% intervals."
        next_step = "No change needed for this issue."
    return Result(
        test="Effective sample size (ESS)",
        checks=(
            "How many independent draws your samples are worth. Draws in a chain resemble their neighbours, "
            "so 4,000 draws may be worth only a few hundred. Both the middle (bulk) and the tails are checked."
        ),
        statistic=lowest,
        p_value=None,
        alpha=None,
        problem=bool(bad),
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        details={"bulk": bulk, "tail": tail, "needed": need, "draws": total},
        statistic_name="lowest ESS",
        key="ess",
        outcome="problem" if bad else "ok",
    )


def divergences(idata) -> Result:
    """Divergent transitions: did the sampler hit regions it could not explore?

    Parameters
    ----------
    idata : InferenceData or DataTree with a ``sample_stats`` group
        (``diverging``), as PyMC, Bambi, CmdStan and NumPyro produce.

    Returns
    -------
    Result
    """
    div = _sample_stat(idata, "diverging", "divergences", "divergent__")
    if div is None:
        raise ValueError(
            "No divergence information (sample_stats.diverging) was found. It comes from NUTS samplers."
        )
    div = np.asarray(div).astype(bool)
    n = int(div.sum())
    total = int(div.size)
    problem = n > 0
    if problem:
        verdict = (
            f"{n} of {format_number(total, 0)} draws ended in a divergence "
            f"({format_number(100 * n / total, 1)}%). There should be none."
        )
        meaning = (
            "The sampler met a part of the posterior it could not explore properly, often a narrow funnel "
            "in hierarchical models. The results can be biased even when R-hat looks fine."
        )
        next_step = (
            "First raise target_accept (for example pm.sample(target_accept=0.95)). If divergences remain, "
            "reparameterise: for hierarchical models, a non-centred form usually fixes it. Do not report "
            "results with divergences as final."
        )
    else:
        verdict = f"No divergent transitions in {format_number(total, 0)} draws."
        meaning = "The sampler explored the posterior without hitting regions it could not handle."
        next_step = "No change needed for this issue."
    return Result(
        test="Divergent transitions (sampler problems)",
        checks=(
            "Whether the sampler ran into parts of the posterior that were too curved for it to follow. "
            "Each such failure is called a divergence."
        ),
        statistic=float(n),
        p_value=None,
        alpha=None,
        problem=problem,
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        details={"divergences": n, "draws": total},
        statistic_name="divergences",
        key="divergences",
        outcome="problem" if problem else "ok",
    )


def energy(idata, threshold: float = 0.3) -> Result:
    """E-BFMI: could the sampler move freely across the posterior?

    Parameters
    ----------
    idata : InferenceData or DataTree with ``sample_stats.energy``
    threshold : float, default 0.3
        E-BFMI below this in any chain is a warning (Betancourt, 2016; Stan).

    Returns
    -------
    Result
    """
    e = _sample_stat(idata, "energy", "energy__")
    if e is None:
        raise ValueError(
            "No energy information (sample_stats.energy) was found. It comes from HMC/NUTS samplers."
        )
    values = _ebfmi(e)
    low = [i for i, v in enumerate(values) if v < threshold]
    worst = float(np.min(values))
    if low:
        verdict = (
            f"{len(low)} chain{'s' if len(low) != 1 else ''} had trouble moving across the posterior "
            f"(lowest E-BFMI {format_number(worst, 2)}, below {threshold:g})."
        )
        meaning = (
            "The sampler explored the posterior slowly, often because of heavy tails or a poorly scaled "
            "parameter. Some parts of the posterior may be under-sampled."
        )
        next_step = (
            "Check priors on scale parameters, standardise predictors, and consider a non-centred "
            "parameterisation. Then sample again."
        )
    else:
        verdict = f"The sampler moved freely: every chain has E-BFMI above {threshold:g} (lowest {format_number(worst, 2)})."
        meaning = "There is no sign that the sampler got stuck in parts of the posterior."
        next_step = "No change needed for this issue."
    return Result(
        test="E-BFMI (sampler energy)",
        checks=(
            "Whether the sampler could travel easily between likely and unlikely parts of the posterior. "
            "Low values (below 0.3) warn that it was held back."
        ),
        statistic=worst,
        p_value=None,
        alpha=None,
        problem=bool(low),
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        details={"ebfmi": [float(v) for v in values], "threshold": threshold},
        statistic_name="lowest E-BFMI",
        key="energy",
        outcome="problem" if low else "ok",
    )


def tree_depth(idata, max_depth: int | None = None) -> Result:
    """How often NUTS hit its maximum tree depth.

    Parameters
    ----------
    idata : InferenceData or DataTree with ``sample_stats.tree_depth`` or
        ``sample_stats.reached_max_treedepth``
    max_depth : int, optional
        The sampler's limit. Defaults to the largest depth seen, which is the
        limit whenever it was reached (PyMC and Stan default to 10).

    Returns
    -------
    Result
    """
    hit = _sample_stat(idata, "reached_max_treedepth")
    if hit is None:
        depth = _sample_stat(idata, "tree_depth", "treedepth__")
        if depth is None:
            raise ValueError("No tree depth information found in sample_stats.")
        depth = np.asarray(depth, dtype=float)
        limit = float(max_depth) if max_depth is not None else 10.0
        hit = depth >= limit
    hit = np.asarray(hit).astype(bool)
    share = float(hit.mean())
    problem = share > 0.01
    if problem:
        verdict = f"{format_number(100 * share, 1)}% of draws hit the maximum tree depth."
        meaning = (
            "This is an efficiency warning, not a sign of wrong results: the sampler needed very long "
            "trajectories, so sampling was slow and draws may be strongly linked."
        )
        next_step = (
            "Check the effective sample size. If it is fine, you can report the results. To speed up, "
            "standardise predictors or reparameterise; raising max_treedepth is a last resort."
        )
    else:
        verdict = f"Tree depth is fine: {format_number(100 * share, 1)}% of draws hit the limit."
        meaning = "The sampler worked efficiently."
        next_step = "No change needed for this issue."
    return Result(
        test="Tree depth (sampler efficiency)",
        checks="How often the sampler needed its longest allowed steps, a sign of slow, inefficient sampling.",
        statistic=share,
        p_value=None,
        alpha=None,
        problem=problem,
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        details={"share_at_max": share},
        statistic_name="share at maximum",
        key="tree_depth",
        outcome="problem" if problem else "ok",
    )


def ppc(idata, var_name: str | None = None, alpha: float = 0.05) -> Result:
    """Posterior predictive check: does data simulated from the model look like yours?

    Compares the mean, the standard deviation, and for counts or yes/no data
    the share of zeros, between your data and data simulated from the
    fitted model.

    Parameters
    ----------
    idata : InferenceData or DataTree with ``posterior_predictive`` and
        ``observed_data`` groups. In PyMC, run
        ``pm.sample_posterior_predictive(idata, extend_inferencedata=True)``.
    var_name : str, optional
        The outcome variable. Needed only if there are several.
    alpha : float, default 0.05
        A posterior predictive p-value below alpha/2 or above 1 - alpha/2
        counts as a mismatch.

    Returns
    -------
    Result
        ``details`` holds the posterior predictive p-value for each summary.

    Notes
    -----
    The posterior predictive p-value is the share of simulated data sets
    whose summary is at least as large as the observed one (Gelman et al.,
    Bayesian Data Analysis, ch. 6). Values near 0 or 1 mean the model does
    not reproduce that feature of the data.
    """
    pp = _group(idata, "posterior_predictive")
    ob = _group(idata, "observed_data")
    if not pp or not ob:
        raise ValueError(
            "No posterior predictive samples found. In PyMC run "
            "pm.sample_posterior_predictive(idata, extend_inferencedata=True); in Bambi run "
            "model.predict(idata, kind='response') first."
        )
    common = [k for k in pp if k in ob]
    if var_name is None:
        if len(common) != 1:
            raise ValueError(f"Several outcome variables found ({common}); pass var_name=...")
        var_name = common[0]
    if var_name not in pp or var_name not in ob:
        raise ValueError(f"{var_name!r} is not in both posterior_predictive and observed_data.")

    def arr(v):
        return np.asarray(v[1] if isinstance(v, tuple) else v, dtype=float)

    yrep = arr(pp[var_name])
    y = arr(ob[var_name]).ravel()
    yrep = yrep.reshape(-1, y.size)
    summaries: dict[str, Callable[..., Any]] = {
        "mean": np.mean,
        "standard deviation": lambda a, axis=None: np.std(a, axis=axis, ddof=1),
    }
    is_count = np.all(y >= 0) and np.allclose(y, np.round(y))
    if is_count and np.any(y == 0):
        summaries["share of zeros"] = lambda a, axis=None: np.mean(a == 0, axis=axis)
    pvals = {}
    for name, fn in summaries.items():
        t_obs = fn(y)
        t_rep = fn(yrep, axis=1)
        pvals[name] = float(np.mean(t_rep >= t_obs))
    off = {k: v for k, v in pvals.items() if v < alpha / 2 or v > 1 - alpha / 2}
    worst = min(pvals.values(), key=lambda v: min(v, 1 - v))
    if off:
        listed = ", ".join(f"{k} (p = {format_number(v, 2)})" for k, v in off.items())
        verdict = f"Data simulated from the model do not match your data on: {listed}."
        meaning = (
            "The model cannot reproduce this feature of the data. For example, if the standard deviation "
            "is off, real outcomes vary more (or less) than the model allows. Conclusions that depend on "
            "that feature are doubtful."
        )
        next_step = (
            "Change the likelihood to fit the data: a Student-t instead of a normal for outliers, a negative "
            "binomial instead of a Poisson for extra variance, or a zero-inflated model for extra zeros. "
            "Plot the check with arviz to see where the model misses."
        )
    else:
        listed = ", ".join(f"{k} p = {format_number(v, 2)}" for k, v in pvals.items())
        verdict = f"Data simulated from the model look like your data ({listed}; values near 0.5 are ideal)."
        meaning = (
            "On these summaries, your data look like a typical draw from the fitted model. This supports "
            "the model's assumptions, though it cannot check everything."
        )
        next_step = "No change needed for this issue. A plot of the check is a good figure for a report."
    return Result(
        test="Posterior predictive check (model fit)",
        checks=(
            "Whether data simulated from the fitted model look like the data you have, compared on the "
            "mean, the spread and, for counts, the share of zeros."
        ),
        statistic=worst,
        p_value=None,
        alpha=alpha,
        problem=bool(off),
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        details={"ppp": pvals, "variable": var_name},
        statistic_name="most extreme predictive p",
        key="ppc",
        outcome="problem" if off else "ok",
    )


def loo(idata, var_name: str | None = None) -> Result:
    """Leave-one-out cross-validation (PSIS-LOO) with its Pareto k check.

    Needs ArviZ (``pip install "plainmetrics[bayes]"``) and a
    ``log_likelihood`` group (in PyMC, ``pm.sample(idata_kwargs={"log_likelihood": True})``
    or ``pm.compute_log_likelihood(idata)``).

    Returns
    -------
    Result
        ``statistic`` is the expected log predictive density (elpd_loo);
        higher is better when comparing models on the same data.

    Notes
    -----
    Pareto k above 0.7 means the estimate for that observation is unreliable
    (Vehtari, Gelman and Gabry, 2017; Vehtari et al., 2024).
    """
    try:
        import arviz as az
    except ImportError as err:
        raise ImportError('loo() needs ArviZ. Install it with: pip install "plainmetrics[bayes]"') from err
    if _group(idata, "log_likelihood") is None:
        raise ValueError(
            "No log_likelihood group found. In PyMC use pm.sample(idata_kwargs={'log_likelihood': True}) "
            "or pm.compute_log_likelihood(idata)."
        )
    kwargs = {"var_name": var_name} if var_name else {}
    res = az.loo(idata, **kwargs)
    elpd = float(getattr(res, "elpd", getattr(res, "elpd_loo", np.nan)))
    se = float(getattr(res, "se", np.nan))
    p_loo = float(getattr(res, "p", getattr(res, "p_loo", np.nan)))
    k = np.asarray(getattr(res, "pareto_k", np.array([])), dtype=float).ravel()
    n_bad = int(np.sum(k > 0.7))
    n = int(k.size)
    problem = n_bad > 0
    if problem:
        verdict = (
            f"The leave-one-out estimate is unreliable for {n_bad} of {n} observations (Pareto k above 0.7)."
        )
        meaning = (
            "These observations are so influential that the model fitted without them would look quite "
            "different. The model may not describe them well; they may be outliers."
        )
        next_step = (
            "Look at those observations (details['high_k']). Consider a more robust likelihood such as "
            "Student-t, or use exact cross-validation for those points (az.reloo)."
        )
    else:
        verdict = (
            f"The leave-one-out estimate is reliable: all Pareto k values are at or below 0.7. "
            f"elpd_loo = {format_number(elpd, 1)} (SE {format_number(se, 1)})."
        )
        meaning = (
            "elpd_loo measures how well the model would predict new data like yours. On its own the "
            "number has no scale; use it to compare models fitted to the same data, where higher is better."
        )
        next_step = "To compare models, compute loo for each and use az.compare(). Differences under about 4 are small."
    return Result(
        test="PSIS-LOO cross-validation (predictive fit)",
        checks=(
            "How well the model would predict each observation if that observation were left out, and "
            "whether that estimate can be trusted for every observation."
        ),
        statistic=elpd,
        p_value=None,
        alpha=None,
        problem=problem,
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        details={
            "elpd_loo": elpd,
            "se": se,
            "p_loo": p_loo,
            "high_k": [int(i) for i in np.where(k > 0.7)[0]],
            "max_k": float(np.max(k)) if n else None,
        },
        statistic_name="elpd_loo",
        key="loo",
        outcome="problem" if problem else "ok",
    )


# ---------------------------------------------------------------------------
# One-call entry points
# ---------------------------------------------------------------------------


def _collect(idata, var_names, include_loo=True):
    results, notes = [], []

    def _try(name, fn, *a, **k):
        try:
            results.append(fn(*a, **k))
        except ImportError as err:
            notes.append(f"{name} was skipped: {err}")
        except ValueError as err:
            notes.append(f"{name} was skipped: {err}")

    _try("R-hat", rhat, idata, var_names=var_names)
    _try("Effective sample size", ess, idata, var_names=var_names)
    if not isinstance(idata, dict):
        _try("Divergences", divergences, idata)
        _try("E-BFMI", energy, idata)
        _try("Tree depth", tree_depth, idata)
        _try("Posterior predictive check", ppc, idata)
        if include_loo:
            _try("PSIS-LOO", loo, idata)
    return results, notes


def diagnose(idata, var_names=None) -> Report:
    """Run every Bayesian check that the samples allow, in one call.

    Convergence (R-hat, effective sample size), sampler health
    (divergences, E-BFMI, tree depth) and model fit (posterior predictive
    check, PSIS-LOO). Checks whose information is missing are skipped with
    a note that says how to add it.

    Parameters
    ----------
    idata : InferenceData, DataTree or dict of (chain, draw) arrays
    var_names : list of str, optional
        Restrict the convergence checks to these parameters.

    Returns
    -------
    Report
    """
    results, notes = _collect(idata, var_names)
    items = _posterior_arrays(idata, var_names)
    chains, draws = items[0][1].shape[:2]
    title = f"Bayesian checks ({chains} chain{'s' if chains != 1 else ''} x {draws} draws)"
    return Report(title=title, results=results, notes=notes)


def explain(idata, hdi_prob: float = 0.94, rope=None, var_names=None, checks: bool = True) -> ModelReport:
    """Explain a Bayesian regression in plain English.

    For each parameter: the posterior mean, the highest density interval
    (HDI), the probability that the effect is positive or negative, and,
    if you give a region of practical equivalence (ROPE), the probability
    that the effect is too small to matter. Then the convergence and fit
    checks from :func:`diagnose`.

    Parameters
    ----------
    idata : InferenceData, DataTree or dict of (chain, draw) arrays
    hdi_prob : float, default 0.94
        Probability mass of the credible interval. ArviZ uses 0.94 by default
        to remind readers that 95% is a convention, not a rule.
    rope : tuple (low, high) or dict {parameter: (low, high)}, optional
        Effects inside this range count as "too small to matter". For
        standardised effects, (-0.1, 0.1) is a common choice (Kruschke, 2018).
    var_names : list of str, optional
        Parameters to describe. By default all except internal transformed ones.
    checks : bool, default True

    Returns
    -------
    ModelReport
    """
    if not 0 < hdi_prob < 1:
        raise ValueError("hdi_prob must be between 0 and 1, for example 0.94.")
    items = _posterior_arrays(idata, var_names)
    level = format_number(hdi_prob * 100, 0)
    coefs = []
    for name, arr in items:
        x = arr.ravel()
        mean = float(np.mean(x))
        lo, hi = _hdi(x, hdi_prob)
        p_pos = float(np.mean(x > 0))
        pd_ = max(p_pos, 1 - p_pos)
        direction = "positive" if p_pos >= 0.5 else "negative"
        sent = (
            f"{name}: most likely around {format_number(mean)}. There is a {level}% probability it lies "
            f"between {format_number(lo)} and {format_number(hi)}, and a "
            f"{format_number(100 * pd_, 0)}% probability that it is {direction}."
        )
        details: dict[str, Any] = {"prob_positive": p_pos, "prob_direction": pd_, "hdi_prob": hdi_prob}
        r = None
        if isinstance(rope, dict):
            base = name.split("[")[0]
            r = rope.get(name, rope.get(base))
        elif rope is not None:
            r = rope
        if r is not None:
            r_lo, r_hi = float(r[0]), float(r[1])
            in_rope = float(np.mean((x >= r_lo) & (x <= r_hi)))
            details["prob_in_rope"] = in_rope
            details["rope"] = (r_lo, r_hi)
            sent += (
                f" The probability that it is too small to matter (between {format_number(r_lo)} and "
                f"{format_number(r_hi)}) is {format_number(100 * in_rope, 0)}%."
            )
        if pd_ >= 0.975:
            clear = True
        elif lo <= 0 <= hi:
            clear = False
        else:
            clear = True
        coefs.append(Coefficient(name, mean, lo, hi, None, clear, sent, None, "", details))
    results, notes = _collect(idata, var_names) if checks else ([], [])
    chains, draws = items[0][1].shape[:2]
    return ModelReport(
        title=f"Bayesian checks ({chains} chain{'s' if chains != 1 else ''} x {draws} draws)",
        results=results,
        notes=notes,
        model="Bayesian model (posterior samples)",
        about=(
            "A Bayesian model gives a full distribution of plausible values for each parameter, called the "
            "posterior, instead of one estimate and a p-value. It combines your data with prior beliefs."
        ),
        reading=(
            f"The {level}% interval is a credible interval: given the model and priors, the parameter lies in "
            "it with that probability, which is the statement people often wrongly read into a confidence "
            "interval. The probability of direction says how sure we can be about the sign. Trust these "
            "numbers only if the checks below pass."
        ),
        fit=[],
        coefficients=coefs,
    )
