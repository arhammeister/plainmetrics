"""Loss models: the size of losses, what a policy pays, and the total of many claims (added in 0.5.0).

One call each, following Klugman, Panjer & Willmot, *Loss Models: From Data to Decisions*:

- :func:`fit_losses` - fit common loss distributions by maximum likelihood, also when losses
  below a deductible were never reported (truncation) or losses above a policy limit are only
  known to be "at least the limit" (censoring); compares them by AIC, BIC, Kolmogorov-Smirnov
  and Anderson-Darling.
- :func:`coverage` - what a policy with a deductible, a limit, coinsurance and inflation pays on
  average, per loss and per payment; limited expected values and the loss elimination ratio.
- :func:`aggregate_loss` - the distribution of the total of all claims in a year (frequency x
  severity), by the Panjer recursion or by simulation; VaR, TVaR and stop-loss premiums.

Every number is checked against R (actuar 3.3-4 and MASS 7.3-60) in ``tests/test_loss_models.py``;
the R script is ``tests/reference/loss_models.R``. The "pareto" here is the Pareto type II
(Lomax) of actuar and KPW: F(x) = 1 - (scale / (x + scale))^shape for x > 0.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

from ._advice_core import Msg, join
from ._calc import CalcResult, Figure, M, add_columns, calc, money, need_matplotlib, num, pct

__all__ = ["fit_losses", "coverage", "aggregate_loss"]

MAX_LOSSES = 1_000_000
MAX_DRAWS = 10_000_000
MAX_GRID = 100_000
DEFAULT_SEED = 20270101

add_columns(
    {
        "distribution": "distribusi",
        "parameters": "parameter",
        "n_parameters": "jumlah_parameter",
        "log_likelihood": "log_likelihood",
        "aic": "aic",
        "bic": "bic",
        "delta_aic": "selisih_aic",
        "ks": "ks",
        "ad": "ad",
        "chi_square": "khi_kuadrat",
        "p_value": "nilai_p",
        "measure": "ukuran",
        "per_loss": "per_kerugian",
        "per_payment": "per_pembayaran",
        "amount": "jumlah",
        "limited_mean": "rata_rata_terbatas",
        "limited_second_moment": "momen_kedua_terbatas",
        "cdf": "peluang_kumulatif",
        "inflation": "inflasi",
        "expected_per_loss": "harapan_per_kerugian",
        "change": "perubahan",
        "level": "tingkat",
        "var": "var",
        "tvar": "tvar",
        "exact": "eksak",
        "computed": "terhitung",
        "retention": "retensi",
        "stop_loss_premium": "premi_stop_loss",
    }
)


# --------------------------------------------------------------------------------------------
# Distributions
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Spec:
    params: tuple[str, ...]
    label: Msg


DISTRIBUTIONS: dict[str, _Spec] = {
    "exponential": _Spec(("scale",), M("exponential", "eksponensial")),
    "gamma": _Spec(("shape", "scale"), M("gamma", "gamma")),
    "lognormal": _Spec(("meanlog", "sdlog"), M("lognormal", "lognormal")),
    "weibull": _Spec(("shape", "scale"), M("Weibull", "Weibull")),
    "pareto": _Spec(("shape", "scale"), M("Pareto (Lomax, type II)", "Pareto (Lomax, tipe II)")),
    "loglogistic": _Spec(("shape", "scale"), M("log-logistic", "log-logistik")),
}

_ALIASES = {
    "exp": "exponential",
    "expon": "exponential",
    "eksponensial": "exponential",
    "lnorm": "lognormal",
    "log-normal": "lognormal",
    "lomax": "pareto",
    "pareto2": "pareto",
    "llogis": "loglogistic",
    "log-logistic": "loglogistic",
    "fisk": "loglogistic",
}


def dist_name(dist: Any, func: str) -> str:
    """The standard name of a distribution, or a clear error."""
    if not isinstance(dist, str):
        raise TypeError(
            f"{func}: the distribution must be a name such as 'gamma'; got {type(dist).__name__}."
        )
    key = dist.strip().lower().replace("_", "")
    key = _ALIASES.get(key, key)
    if key not in DISTRIBUTIONS:
        raise ValueError(f"{func}: unknown distribution {dist!r}. Choose one of: {', '.join(DISTRIBUTIONS)}.")
    return key


def check_params(dist: str, params: Any, func: str) -> dict[str, float]:
    """Check a parameter dictionary: every name present, finite, and positive where it must be."""
    if not isinstance(params, Mapping):
        raise TypeError(
            f"{func}: give the parameters as a dictionary, for example "
            f"{dict.fromkeys(DISTRIBUTIONS[dist].params, 1.0)}."
        )
    out: dict[str, float] = {}
    for p in DISTRIBUTIONS[dist].params:
        if p not in params:
            raise ValueError(f"{func}: the {dist} distribution needs the parameter {p!r}.")
        try:
            v = float(params[p])
        except (TypeError, ValueError):
            raise TypeError(f"{func}: the parameter {p!r} must be a number.") from None
        if not math.isfinite(v):
            raise ValueError(f"{func}: the parameter {p!r} must be a finite number.")
        if p != "meanlog" and v <= 0:
            raise ValueError(f"{func}: the parameter {p!r} must be greater than 0.")
        out[p] = v
    extra = set(params) - set(out)
    if extra:
        raise ValueError(
            f"{func}: the {dist} distribution has no parameter {sorted(extra)[0]!r}; "
            f"it uses {', '.join(DISTRIBUTIONS[dist].params)}."
        )
    return out


def frozen(dist: str, p: Mapping[str, float]) -> Any:
    """The scipy distribution object for a distribution name and parameters."""
    if dist == "exponential":
        return stats.expon(scale=p["scale"])
    if dist == "gamma":
        return stats.gamma(a=p["shape"], scale=p["scale"])
    if dist == "lognormal":
        return stats.lognorm(s=p["sdlog"], scale=math.exp(p["meanlog"]))
    if dist == "weibull":
        return stats.weibull_min(c=p["shape"], scale=p["scale"])
    if dist == "pareto":
        return stats.lomax(c=p["shape"], scale=p["scale"])
    return stats.fisk(c=p["shape"], scale=p["scale"])


def lev(dist: str, p: Mapping[str, float], limit: Any, order: int = 1) -> Any:
    """Limited moment E[min(X, limit)^order] (order 1 or 2); ``limit`` may be an array or inf.

    Closed forms from KPW Appendix A; the Pareto and log-logistic forms are written so that they
    stay accurate for every shape (no special cases at shape = 1 or 2).
    """
    c = np.asarray(limit, dtype=float)
    k = float(order)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if dist in ("exponential", "gamma", "weibull"):
            if dist == "exponential":
                a, th, z = 1.0, p["scale"], c / p["scale"]
            elif dist == "gamma":
                a, th, z = p["shape"], p["scale"], c / p["scale"]
            else:
                a, th, z = 1.0, p["scale"], (c / p["scale"]) ** p["shape"]
            if dist == "weibull":
                tau = p["shape"]
                full = th**k * special.gamma(1 + k / tau)
                low = full * special.gammainc(1 + k / tau, z)
                tail = np.exp(-z)
            else:
                full = th**k * np.exp(special.gammaln(a + k) - special.gammaln(a))
                low = full * special.gammainc(a + k, z)
                tail = special.gammaincc(a, z)
            out = np.where(np.isinf(c), full, low + np.where(tail > 0, c**k * tail, 0.0))
        elif dist == "lognormal":
            mu, s = p["meanlog"], p["sdlog"]
            full = math.exp(k * mu + k * k * s * s / 2)
            lc = np.log(c)
            low = full * stats.norm.cdf((lc - mu - k * s * s) / s)
            tail = stats.norm.sf((lc - mu) / s)
            out = np.where(np.isinf(c), full, low + np.where(tail > 0, c**k * tail, 0.0))
        elif dist == "pareto":
            al, th = p["shape"], p["scale"]
            L = np.log1p(c / th)
            if order == 1:
                fin = th * L * special.exprel((1 - al) * L)
            else:
                fin = 2 * th * th * L * (special.exprel((2 - al) * L) - special.exprel((1 - al) * L))
            full = (
                th**k * special.gamma(k + 1) * math.exp(special.gammaln(al - k) - special.gammaln(al))
                if al > k
                else math.inf
            )
            out = np.where(np.isinf(c), full, fin)
        else:
            g, th = p["shape"], p["scale"]
            a = k / g
            t = (c / th) ** g
            u = t / (1 + t)
            fin = th**k * u**a * special.hyp2f1(a, a, a + 1, u)
            full = th**k * a * math.pi / math.sin(a * math.pi) if g > k else math.inf
            out = np.where(np.isinf(c), full, fin)
    out = np.where(c <= 0, 0.0, out)
    return float(out) if out.ndim == 0 else out


def moment(dist: str, p: Mapping[str, float], order: int = 1) -> float:
    """E[X^order]; infinite when it does not exist."""
    return float(lev(dist, p, math.inf, order))


def params_text(p: Mapping[str, float]) -> str:
    return ", ".join(f"{k} = {num(v, 4)}" for k, v in p.items())


def resolve(dist: Any, params: Any, func: str) -> tuple[str, dict[str, float]]:
    """A distribution and its parameters from a name + dict, or from a fit_losses result.

    ``resolve(fit, None)`` takes the best fit; ``resolve("gamma", fit)`` the gamma fit.
    """
    if isinstance(dist, CalcResult):
        if dist.key != "fit_losses":
            raise TypeError(
                f"{func}: give a result of fit_losses, or a distribution name and its parameters."
            )
        if params is not None:
            raise ValueError(
                f"{func}: with a fit_losses result, leave params out (the fitted values are used)."
            )
        best = str(dist.values["best"])
        return best, dict(dist.values["params"][best])
    name = dist_name(dist, func)
    if isinstance(params, CalcResult):
        if params.key != "fit_losses":
            raise TypeError(f"{func}: params must be a dictionary or a fit_losses result.")
        fitted = params.values["params"]
        if name not in fitted or fitted[name] is None:
            raise ValueError(f"{func}: the fit_losses result has no {name} fit.")
        return name, dict(fitted[name])
    if params is None:
        raise ValueError(
            f"{func}: give the parameters of the {name} distribution, for example "
            f"params={dict.fromkeys(DISTRIBUTIONS[name].params, 1.0)}."
        )
    return name, check_params(name, params, func)


def as_numbers(x: Any, func: str, what: str = "losses") -> np.ndarray:
    """A 1-D float array from a list, array or Series, checked for size and missing values."""
    if isinstance(x, (str, bytes, Mapping)):
        raise TypeError(f"{func}: {what} must be a list, array or column of numbers.")
    try:
        arr = np.asarray(x, dtype=float)
    except (TypeError, ValueError):
        raise TypeError(f"{func}: {what} must contain numbers only.") from None
    if arr.ndim != 1:
        raise ValueError(f"{func}: {what} must be one column of numbers, not a table.")
    if arr.size > MAX_LOSSES:
        raise ValueError(f"{func}: at most {MAX_LOSSES:,} {what}; got {arr.size:,}. Use a sample.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{func}: {what} contain missing or infinite values; remove them first.")
    return arr


def _number(
    x: Any, name: str, func: str, *, low: float = 0.0, inclusive: bool = True, inf_ok: bool = False
) -> float:
    if isinstance(x, bool):
        raise TypeError(f"{func}: {name} must be a number, not True/False.")
    if isinstance(x, (str, bytes)):
        raise TypeError(f"{func}: {name} must be a number, not text (write 0.2, not '0.2').")
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise TypeError(f"{func}: {name} must be a number.") from None
    if math.isnan(v) or (math.isinf(v) and not inf_ok):
        raise ValueError(f"{func}: {name} must be a finite number.")
    if v < low or (v == low and not inclusive):
        sign = ">=" if inclusive else ">"
        raise ValueError(f"{func}: {name} must be {sign} {num(low)}; got {num(v)}.")
    return v


# --------------------------------------------------------------------------------------------
# fit_losses
# --------------------------------------------------------------------------------------------


def _to_params(dist: str, v: np.ndarray) -> dict[str, float]:
    names = DISTRIBUTIONS[dist].params
    out = {}
    for name, val in zip(names, v, strict=True):
        out[name] = float(val) if name == "meanlog" else float(np.exp(val))
    return out


def _from_params(dist: str, p: Mapping[str, float]) -> np.ndarray:
    return np.array([p[n] if n == "meanlog" else math.log(p[n]) for n in DISTRIBUTIONS[dist].params])


def _start(dist: str, x: np.ndarray, w: np.ndarray | None = None) -> dict[str, float]:
    """Rough starting values (method of moments on x and log x, optionally weighted by w)."""
    wt = np.ones(x.size) if w is None else w
    m = float(np.average(x, weights=wt))
    v = float(np.average((x - m) ** 2, weights=wt))
    lx = np.log(x)
    ml = float(np.average(lx, weights=wt))
    sl = max(math.sqrt(float(np.average((lx - ml) ** 2, weights=wt))), 1e-3)
    if dist == "exponential":
        return {"scale": m}
    if dist == "gamma":
        return {"shape": m * m / v if v > 0 else 1.0, "scale": v / m if v > 0 else m}
    if dist == "lognormal":
        return {"meanlog": ml, "sdlog": sl}
    if dist == "weibull":
        tau = 1.2825 / sl
        return {"shape": tau, "scale": math.exp(ml + 0.5772 / tau)}
    if dist == "pareto":
        alpha = 2 * v / (v - m * m) if v > m * m else 3.0
        return {"shape": alpha, "scale": m * (alpha - 1)}
    return {"shape": math.pi / (math.sqrt(3) * sl), "scale": math.exp(ml)}


def _loglik(dist: str, p: Mapping[str, float], x: np.ndarray, cens: np.ndarray, trunc: np.ndarray) -> float:
    rv = frozen(dist, p)
    with np.errstate(divide="ignore", invalid="ignore"):
        ll = float(np.sum(rv.logpdf(x[~cens])))
        if cens.any():
            ll += float(np.sum(rv.logsf(x[cens])))
        pos = trunc > 0
        if pos.any():
            ll -= float(np.sum(rv.logsf(trunc[pos])))
    return ll if math.isfinite(ll) else -math.inf


def _mle(dist: str, x: np.ndarray, cens: np.ndarray, trunc: np.ndarray) -> dict[str, float]:
    """Maximum likelihood with truncation and censoring in the likelihood (KPW chapter 13)."""
    unc = ~cens
    if dist == "exponential":  # closed form: memoryless, so total exposure over number of claims
        return {"scale": float(np.sum(x - trunc) / np.sum(unc))}
    if dist == "lognormal" and not cens.any() and not (trunc > 0).any():
        lx = np.log(x)
        return {"meanlog": float(np.mean(lx)), "sdlog": float(np.sqrt(np.mean((lx - np.mean(lx)) ** 2)))}

    start = _start(dist, x[unc] if unc.sum() >= 2 else x)
    return _maximise(dist, lambda p: _loglik(dist, p, x, cens, trunc), start)


def _maximise(dist: str, loglik: Any, start: Mapping[str, float]) -> dict[str, float]:
    """Maximise a log-likelihood over log-parameters: Nelder-Mead, then BFGS and Nelder-Mead polishing."""

    def nll(v: np.ndarray) -> float:
        if not np.all(np.isfinite(v)) or np.any(np.abs(v) > 700):
            return 1e300
        val = -float(loglik(_to_params(dist, v)))
        return val if math.isfinite(val) else 1e300

    v0 = _from_params(dist, start)
    best = optimize.minimize(
        nll, v0, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 20000}
    )
    for _ in range(3):
        nxt = optimize.minimize(nll, best.x, method="BFGS", options={"gtol": 1e-9})
        if nxt.fun < best.fun - 1e-12:
            best = nxt
        # The function tolerance cannot be finer than the spacing of floating-point numbers near the minimum.
        ftol = max(1e-13, 8 * np.finfo(float).eps * abs(float(best.fun)))
        polish = optimize.minimize(
            nll, best.x, method="Nelder-Mead", options={"xatol": 1e-11, "fatol": ftol, "maxiter": 20000}
        )
        if polish.fun < best.fun - 1e-13:
            best = polish
        else:
            break
    if best.fun >= 1e299:
        raise RuntimeError(f"the {dist} fit did not converge")
    return _to_params(dist, np.asarray(best.x))


def _grouped_loglik(dist: str, p: Mapping[str, float], c: np.ndarray, nj: np.ndarray, t: float) -> float:
    """Grouped-data log-likelihood sum n_j log[F(c_j) - F(c_j-1)] - N log S(t) (KPW section 13.3)."""
    rv = frozen(dist, p)
    with np.errstate(divide="ignore", invalid="ignore"):
        # Differences of survival functions keep the accuracy far in the right tail.
        sf = np.asarray(rv.sf(c), dtype=float)
        pj = sf[:-1] - sf[1:]
        ll = float(np.sum(np.where(nj > 0, nj * np.log(pj), 0.0)))
        if t > 0:
            ll -= float(np.sum(nj)) * float(rv.logsf(t))
    return ll if math.isfinite(ll) else -math.inf


def _mle_grouped(dist: str, c: np.ndarray, nj: np.ndarray, t: float) -> dict[str, float]:
    """Maximum likelihood for grouped losses, started from the group midpoints."""
    top = c[-1] if math.isfinite(c[-1]) else 2 * c[-2]
    mids = (np.maximum(c[:-1], 0.0) + np.minimum(c[1:], top)) / 2
    mids = np.where(mids > 0, mids, top / 100)
    return _maximise(dist, lambda p: _grouped_loglik(dist, p, c, nj, t), _start(dist, mids, nj))


def _chi_square(
    dist: str, p: Mapping[str, float], c: np.ndarray, nj: np.ndarray, t: float
) -> tuple[float, float]:
    """Pearson's chi-square for grouped data, the last group open to infinity (KPW section 16.4.3)."""
    rv = frozen(dist, p)
    sf = np.asarray(rv.sf(c), dtype=float)
    sf[-1] = 0.0
    st = float(rv.sf(t)) if t > 0 else 1.0
    expected = float(np.sum(nj)) * (sf[:-1] - sf[1:]) / st
    with np.errstate(divide="ignore", invalid="ignore"):
        chi = float(np.sum((nj - expected) ** 2 / expected))
    dfree = nj.size - 1 - len(p)
    return chi, float(stats.chi2.sf(chi, dfree)) if dfree > 0 else math.nan


def _gof(
    dist: str, p: Mapping[str, float], x: np.ndarray, cens: np.ndarray, t: float, u: float
) -> tuple[float, float]:
    """Kolmogorov-Smirnov and Anderson-Darling statistics for truncated/censored data (KPW 16.4)."""
    rv = frozen(dist, p)
    n = x.size
    log_st = float(rv.logsf(t)) if t > 0 else 0.0
    ft = float(rv.cdf(t)) if t > 0 else 0.0
    st = math.exp(log_st)

    def fstar(z: np.ndarray) -> np.ndarray:
        return np.asarray(np.clip((rv.cdf(z) - ft) / st, 0.0, 1.0), dtype=float)

    obs = np.sort(x[~cens])
    ys, counts = np.unique(obs, return_counts=True)
    fn = np.cumsum(counts) / n  # empirical cdf at each distinct uncensored value
    fn_before = np.concatenate([[0.0], fn[:-1]])
    fs = fstar(ys)
    ks = float(max(np.max(np.abs(fn - fs)), np.max(np.abs(fn_before - fs))))
    fu = 1.0 if math.isinf(u) else float(fstar(np.array([u]))[0])
    if not math.isinf(u):
        ks = max(ks, abs(float(fn[-1]) - fu))
    # Anderson-Darling, KPW's computing formula with y_0 = t and y_{k+1} = u.
    with np.errstate(divide="ignore", invalid="ignore"):
        grid = np.concatenate([[t], ys, [u]])
        log_s = np.asarray(rv.logsf(grid), dtype=float) - log_st  # log(1 - F*)
        log_s[0] = 0.0
        if math.isinf(u):
            log_s[-1] = -math.inf
        fgrid = np.concatenate([[0.0], fs, [fu]])
        log_f = np.log(fgrid)
        fnj = np.concatenate([[0.0], fn])  # Fn(y_j), j = 0..k
        c1 = (1 - fnj) ** 2
        d1 = log_s[:-1] - log_s[1:]
        term1 = float(np.sum(np.where(c1 > 0, c1 * d1, 0.0)))
        c2 = fn**2
        d2 = log_f[2:] - log_f[1:-1]
        term2 = float(np.sum(np.where(c2 > 0, c2 * d2, 0.0)))
    ad = -n * fu + n * term1 + n * term2
    return ks, float(ad)


def _fit_plot(result: CalcResult, ax: Any = None, *, top: int = 3, **kwargs: Any) -> Any:
    plt = need_matplotlib()
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))
    v = result.values
    t, u = float(v["truncation_point"]), float(v["limit"])
    if v["grouped"]:  # the ogive: share of losses at or below each boundary
        c, nj = np.asarray(v["boundaries"]), np.asarray(v["counts"])
        shown = c[np.isfinite(c)]
        share = np.concatenate([[0.0], np.cumsum(nj) / np.sum(nj)])[: shown.size]
        ax.plot(shown, share, "o-", color="black", label="data")
        hi = float(shown[-1]) * (1.05 if math.isfinite(c[-1]) else 1.5)
    else:
        x, cens = np.asarray(v["losses"]), np.asarray(v["censored"], dtype=bool)
        obs = np.sort(x[~cens])
        ax.step(obs, np.arange(1, obs.size + 1) / x.size, where="post", color="black", label="data")
        hi = float(np.max(x)) * 1.05
    grid = np.linspace(t, min(hi, u) if math.isfinite(u) else hi, 300)
    order = list(result.tables["fits"]["distribution"])[:top]
    for i, name in enumerate(order):
        p = v["params"][name]
        rv = frozen(name, p)
        ft = float(rv.cdf(t)) if t > 0 else 0.0
        st = 1 - ft
        ax.plot(grid, (rv.cdf(grid) - ft) / st, lw=2.5 if i == 0 else 1.2, label=name)
    ax.set_xlabel("loss size")
    ax.set_ylabel("share of losses at or below")
    ax.set_title(kwargs.get("title", "Data (steps) and fitted distributions"))
    ax.legend()
    return ax


def fit_losses(
    losses: Any,
    dists: Sequence[str] = ("exponential", "gamma", "lognormal", "weibull", "pareto", "loglogistic"),
    *,
    truncation: Any = None,
    censoring: Any = None,
    column: str | None = None,
    counts: Any = None,
) -> CalcResult:
    """Fit loss distributions by maximum likelihood and pick the best by AIC.

    Parameters
    ----------
    losses : list, array, Series or DataFrame
        The loss amounts (the whole loss, before any deductible is taken off). With a DataFrame,
        name the column with ``column=``.
    dists : sequence of str
        Distributions to try: "exponential", "gamma", "lognormal", "weibull", "pareto" (Lomax,
        Pareto type II, as in actuar) and "loglogistic".
    truncation : float or array, optional
        A deductible: losses at or below it were never reported (left truncation). One number
        for all losses, or one per loss. Every loss must be at least its deductible.
    censoring : float, array of bool, or column name, optional
        A policy limit: a number (losses at or above it are only known to be "at least" the
        limit), or True/False flags marking which losses are such "at least" values.
    column : str, optional
        The loss column when ``losses`` is a DataFrame.
    counts : list or array, optional
        For grouped losses (only how many fall in each range is known): the number of losses in
        each group. ``losses`` then holds the group boundaries, one more than the counts, for
        example ``losses=[0, 25, 50, 100, 4000], counts=[30, 31, 57, 12]``; the last boundary may be
        ``math.inf`` (an open last group). A ``truncation`` at or below the first boundary is allowed;
        ``censoring`` is not (an open last group already says "at least").

    Returns
    -------
    CalcResult
        The ``fits`` table has each distribution's parameters, log-likelihood, AIC, BIC,
        Kolmogorov-Smirnov (ks) and Anderson-Darling (ad) statistics, best first (for grouped
        losses Pearson's chi-square and its p-value instead).
        ``values["best"]`` names the best fit and ``values["params"]`` holds every fit.
        ``result.plot()`` draws the data against the fitted distributions.

    Notes
    -----
    The likelihood is f(x)/S(d) for a loss above deductible d and S(u)/S(d) for a loss censored at
    u (KPW, *Loss Models*, chapter 13). Untruncated fits match ``MASS::fitdistr``; truncated and
    censored fits match a direct ``optim`` of the same likelihood in R. The KS and AD statistics
    follow KPW section 16.4 (model cdf rescaled to the truncation point); they need one deductible
    and one limit for all losses. Their usual p-value tables do not apply after fitting, so they
    are best used to compare distributions. Grouped losses use sum n_j log[F(c_j) - F(c_j-1)]
    (KPW section 13.3), matching a direct ``optim`` on ``actuar::gdental``; the chi-square test puts the
    model's mass above the last boundary into the last group (KPW section 16.4.3).

    Examples
    --------
    >>> from plainmetrics.loss_models import fit_losses
    >>> fit = fit_losses([141, 16, 46, 40, 351, 259, 317, 1511, 107, 567], dists=("exponential", "gamma"))
    >>> round(fit.values["params"]["exponential"]["scale"], 1)
    335.5
    """
    func = "fit_losses"
    names = _dist_list(dists, func)
    if counts is not None:
        return _fit_grouped(losses, counts, names, truncation, censoring, func)
    if isinstance(losses, pd.DataFrame):
        if column is None or column not in losses.columns:
            raise ValueError(
                f"{func}: name the loss column with column='...'. Your columns are: "
                f"{', '.join(map(str, losses.columns))}."
            )
        if isinstance(censoring, str):
            if censoring not in losses.columns:
                raise ValueError(f"{func}: there is no column {censoring!r} for censoring.")
            censoring = losses[censoring].to_numpy()
        losses = losses[column]
    x = as_numbers(losses, func)
    n = x.size
    if n < 5:
        raise ValueError(f"{func}: needs at least 5 losses to fit a distribution; got {n}.")
    if np.any(x <= 0):
        raise ValueError(f"{func}: every loss must be greater than 0. Remove zero losses (no claim) first.")
    # Truncation (deductible).
    if truncation is None:
        trunc = np.zeros(n)
    elif np.ndim(truncation) == 0:
        trunc = np.full(n, _number(truncation, "truncation", func))
    else:
        trunc = as_numbers(truncation, func, "truncation points")
        if trunc.size != n or np.any(trunc < 0):
            raise ValueError(
                f"{func}: give one truncation point (0 or more) per loss; got {trunc.size} for {n}."
            )
    if np.any(x < trunc):
        raise ValueError(
            f"{func}: some losses are below their deductible. Give the whole loss (the amount before the "
            "deductible is taken off), not the payment."
        )
    # Censoring (policy limit).
    limit = math.inf
    if censoring is None:
        cens = np.zeros(n, dtype=bool)
    elif np.ndim(censoring) == 0 and not isinstance(censoring, (bool, np.bool_)):
        limit = _number(censoring, "censoring (the policy limit)", func, inclusive=False)
        if np.any(x > limit):
            raise ValueError(
                f"{func}: some losses are above the limit {num(limit)}; record them as the limit."
            )
        cens = x >= limit
    else:
        arr = np.asarray(censoring)
        if arr.shape != (n,) or arr.dtype.kind not in "biu" or not np.isin(arr, [0, 1]).all():
            raise ValueError(f"{func}: censoring flags must be one True/False value per loss.")
        cens = arr.astype(bool)
    if (~cens).sum() < 2:
        raise ValueError(f"{func}: needs at least 2 losses that are not censored.")
    if np.unique(x[~cens]).size < 2:
        raise ValueError(f"{func}: all uncensored losses are the same; a distribution cannot be fitted.")
    # One deductible and one limit for everyone? Then KS and AD can be computed.
    single_t = bool(np.all(trunc == trunc[0]))
    t0 = float(trunc[0]) if single_t else math.nan
    if cens.any():
        cvals = np.unique(x[cens])
        single_u = cvals.size == 1 and bool(np.all(x[~cens] <= cvals[0]))
        u0 = float(cvals[0]) if single_u else math.nan
        if math.isinf(limit):
            limit = u0
    else:
        single_u, u0 = True, math.inf
    gof_ok = single_t and single_u

    rows = []
    params: dict[str, dict[str, float] | None] = {}
    failed: list[str] = []
    for name in names:
        try:
            p = _mle(name, x, cens, trunc)
            ll = _loglik(name, p, x, cens, trunc)
            if not math.isfinite(ll):
                raise RuntimeError("no finite likelihood")
        except (RuntimeError, ValueError, FloatingPointError):
            failed.append(name)
            params[name] = None
            continue
        k = len(p)
        ks, ad = _gof(name, p, x, cens, t0, u0) if gof_ok else (math.nan, math.nan)
        params[name] = p
        rows.append(
            {
                "distribution": name,
                "parameters": params_text(p),
                "n_parameters": k,
                "log_likelihood": ll,
                "aic": 2 * k - 2 * ll,
                "bic": k * math.log(n) - 2 * ll,
                "ks": ks,
                "ad": ad,
            }
        )
    notes: list[Msg] = []
    if (trunc > 0).any():
        notes.append(
            M(
                "Losses below the deductible were never reported, so the fit adds back the part of the curve "
                "below it (truncation) instead of pretending small losses do not happen.",
                "Kerugian di bawah deductible tidak pernah dilaporkan, jadi pencocokan memperhitungkan bagian "
                "kurva di bawahnya (truncation) alih-alih menganggap kerugian kecil tidak pernah terjadi.",
            )
        )
    if cens.any():
        notes.append(
            M(
                "{k} losses hit the policy limit; for them we only know the loss was at least that big "
                "(censoring), and the fit uses exactly that.",
                "{k} kerugian mencapai batas polis; untuk itu kita hanya tahu kerugiannya minimal sebesar batas "
                "itu (censoring), dan pencocokan memakai informasi itu apa adanya.",
                k=int(cens.sum()),
            )
        )
    if not gof_ok:
        notes.append(
            M(
                "KS and AD are not shown because the deductibles or limits differ from loss to loss.",
                "KS dan AD tidak ditampilkan karena deductible atau batasnya berbeda-beda antar kerugian.",
            )
        )
    values = {
        "losses": x,
        "censored": cens,
        "truncation_point": t0 if single_t else 0.0,
        "limit": limit,
        "grouped": False,
    }
    return _fit_result(func, rows, params, failed, n, notes, values)


def _dist_list(dists: Any, func: str) -> list[str]:
    """The distributions to try, by their standard names, without repeats."""
    if isinstance(dists, str):
        dists = (dists,)
    names: list[str] = []
    for d in dists:
        nm = dist_name(d, func)
        if nm not in names:
            names.append(nm)
    if not names:
        raise ValueError(f"{func}: give at least one distribution to try.")
    return names


def _groups(boundaries: Any, counts: Any, func: str) -> tuple[np.ndarray, np.ndarray]:
    """Check grouped losses: increasing boundaries (the last may be inf) and whole-number counts."""
    if isinstance(boundaries, (str, bytes, Mapping, pd.DataFrame)) or isinstance(
        counts, (str, bytes, Mapping)
    ):
        raise TypeError(
            f"{func}: with counts=, give the group boundaries and the counts as lists of numbers."
        )
    try:
        c = np.asarray(boundaries, dtype=float)
        nj = np.asarray(counts, dtype=float)
    except (TypeError, ValueError):
        raise TypeError(f"{func}: the group boundaries and counts must be numbers.") from None
    if c.ndim != 1 or nj.ndim != 1 or nj.size < 2 or nj.size > 1000:
        raise ValueError(f"{func}: give 2 to 1,000 groups (counts) and their boundaries as two lists.")
    if c.size != nj.size + 1:
        raise ValueError(
            f"{func}: give one more boundary than counts (each group runs from one boundary to the next); "
            f"got {c.size} boundaries for {nj.size} counts."
        )
    if np.isnan(c).any() or np.isinf(c[:-1]).any() or c[-1] == -math.inf:
        raise ValueError(f"{func}: the boundaries must be numbers; only the last one may be math.inf.")
    if c[0] < 0 or np.any(np.diff(c) <= 0):
        raise ValueError(
            f"{func}: the boundaries must start at 0 or more and go up, for example [0, 25, 50, 100]."
        )
    if not np.all(np.isfinite(nj)) or np.any(nj < 0) or np.any(nj != np.round(nj)) or nj.sum() > 1e12:
        raise ValueError(f"{func}: the counts must be whole numbers of 0 or more.")
    if nj.sum() < 5 or np.count_nonzero(nj) < 2:
        raise ValueError(f"{func}: needs at least 5 losses in at least 2 groups to fit a distribution.")
    return c, nj


def _fit_grouped(
    losses: Any, counts: Any, names: list[str], truncation: Any, censoring: Any, func: str
) -> CalcResult:
    """fit_losses for grouped losses (counts per range)."""
    if censoring is not None:
        raise ValueError(
            f"{func}: with grouped losses (counts=), leave censoring out; end the last group at math.inf "
            "instead, which says the losses there are only known to be above the last finite boundary."
        )
    c, nj = _groups(losses, counts, func)
    t = 0.0 if truncation is None else _number(truncation, "truncation", func)
    if t > c[0]:
        raise ValueError(
            f"{func}: the truncation point ({num(t)}) must be at or below the first boundary ({num(c[0])})."
        )
    n = int(nj.sum())
    rows = []
    params: dict[str, dict[str, float] | None] = {}
    failed: list[str] = []
    for name in names:
        try:
            p = _mle_grouped(name, c, nj, t)
            ll = _grouped_loglik(name, p, c, nj, t)
            if not math.isfinite(ll):
                raise RuntimeError("no finite likelihood")
        except (RuntimeError, ValueError, FloatingPointError):
            failed.append(name)
            params[name] = None
            continue
        k = len(p)
        chi, pv = _chi_square(name, p, c, nj, t)
        params[name] = p
        rows.append(
            {
                "distribution": name,
                "parameters": params_text(p),
                "n_parameters": k,
                "log_likelihood": ll,
                "aic": 2 * k - 2 * ll,
                "bic": k * math.log(n) - 2 * ll,
                "chi_square": chi,
                "p_value": pv,
            }
        )
    notes = [
        M(
            "The losses come in {k} groups (only how many fall in each range is known), so the fit uses the chance "
            "of each range.",
            "Kerugian datang dalam {k} kelompok (hanya diketahui berapa banyak yang jatuh di setiap rentang), jadi "
            "pencocokan memakai peluang setiap rentang.",
            k=nj.size,
        )
    ]
    if t > 0:
        notes.append(
            M(
                "Losses below {t} were never reported, and the fit allows for that (truncation).",
                "Kerugian di bawah {t} tidak pernah dilaporkan, dan pencocokan memperhitungkannya (truncation).",
                t=money(t),
            )
        )
    values = {"boundaries": c, "counts": nj, "truncation_point": t, "limit": math.inf, "grouped": True}
    return _fit_result(func, rows, params, failed, n, notes, values)


def _fit_result(
    func: str,
    rows: list[dict[str, Any]],
    params: dict[str, dict[str, float] | None],
    failed: list[str],
    n: int,
    notes: list[Msg],
    extra: dict[str, Any],
) -> CalcResult:
    """The fit_losses result: the table, best fit and text, shared by individual and grouped losses."""
    if not rows:
        raise ValueError(f"{func}: none of the distributions could be fitted; check the losses.")
    table = pd.DataFrame(rows).sort_values("aic", kind="stable").reset_index(drop=True)
    table.insert(5, "delta_aic", table["aic"] - table["aic"].iloc[0])
    best = str(table["distribution"].iloc[0])
    close = [str(d) for d in table.loc[table["delta_aic"] < 2, "distribution"].iloc[1:]]
    best_label = DISTRIBUTIONS[best].label
    if close:
        close_msg = M(
            "But {others} {verb} almost as good (AIC within 2), so the data cannot really choose between them.",
            "Tetapi {others} hampir sama baiknya (selisih AIC kurang dari 2), jadi data belum bisa benar-benar "
            "memilih di antara {which}.",
            others=", ".join(close),
            verb="is" if len(close) == 1 else "are",
            which="keduanya" if len(close) == 1 else "semuanya",
        )
    else:
        close_msg = M(
            "No other distribution comes within 2 AIC points, so this choice is clear.",
            "Tidak ada distribusi lain yang selisih AIC-nya kurang dari 2, jadi pilihan ini cukup jelas.",
        )
    if failed:
        notes.append(M("Could not fit: {f}.", "Gagal dicocokkan: {f}.", f=", ".join(failed)))
    if "pareto" in params and params["pareto"] is not None and params["pareto"]["shape"] > 1e4:
        notes.append(
            M(
                "The Pareto shape ran off to a huge value: the data have a lighter tail than any Pareto, so the "
                "Pareto fit is really an exponential.",
                "Parameter bentuk Pareto menjadi sangat besar: ekor data lebih ringan daripada Pareto mana pun, "
                "jadi hasil Pareto sebenarnya sama dengan eksponensial.",
            )
        )
    note_msg = M(" {n}", " {n}", n=join(notes)) if notes else M("", "")
    if extra["grouped"]:
        pv = float(table["p_value"].iloc[0])
        gof_msg = M(
            "The chi-square test compares the number of losses in each group with the number the curve expects; a "
            "p-value below 0.05 means the curve does not fit (for the best fit it is {p}).",
            "Uji chi-square membandingkan banyaknya kerugian di setiap kelompok dengan banyaknya yang diharapkan "
            "kurva; nilai p di bawah 0,05 berarti kurva tidak cocok (untuk yang terbaik nilainya {p}).",
            p=num(pv),
        )
    else:
        gof_msg = M(
            "KS is the biggest gap between the data's curve and the fitted curve, and AD is like KS but looks harder "
            "at the tails, where the big losses are; smaller is better for both.",
            "KS adalah selisih terbesar antara kurva data dan kurva hasil pencocokan, dan AD mirip KS tetapi lebih "
            "memperhatikan ekor, tempat kerugian besar berada; untuk keduanya makin kecil makin baik.",
        )
    bp = dict(params[best] or {})
    return calc(
        name=M("Fitting loss distributions", "Mencocokkan distribusi kerugian"),
        key="fit_losses",
        works_out=M(
            "Which common curve best describes how big the losses are, by maximum likelihood (the parameter "
            "values that make these losses most likely).",
            "Kurva umum mana yang paling cocok menggambarkan besar kerugian, dengan maximum likelihood (nilai "
            "parameter yang membuat kerugian ini paling mungkin terjadi).",
        ),
        answer=M(
            "The {best} distribution fits best ({params}; AIC = {aic}). {close}",
            "Distribusi {best} paling cocok ({params}; AIC = {aic}). {close}",
            best=best_label,
            params=params_text(bp),
            aic=num(float(table["aic"].iloc[0]), 2),
            close=close_msg,
        ),
        meaning=M(
            "AIC and BIC reward a good fit and punish extra parameters; lower is better. {gof}{notes}",
            "AIC dan BIC memberi nilai baik untuk kecocokan dan hukuman untuk parameter tambahan; makin kecil makin "
            "baik. {gof}{notes}",
            gof=gof_msg,
            notes=note_msg,
        ),
        next_step=M(
            "Look at result.plot() to see the fit, especially for the largest losses. Then price a deductible or "
            "limit with pm.coverage(result), or add up a year of claims with pm.aggregate_loss.",
            "Lihat result.plot() untuk melihat kecocokannya, terutama untuk kerugian terbesar. Lalu hitung efek "
            "deductible atau batas dengan pm.coverage(result), atau jumlahkan klaim setahun dengan "
            "pm.aggregate_loss.",
        ),
        figures=[
            Figure(M("best fit", "paling cocok"), None, best_label),
            Figure(M("AIC", "AIC"), float(table["aic"].iloc[0]), num(float(table["aic"].iloc[0]), 2)),
            Figure(M("losses", "kerugian"), n, str(n)),
        ],
        tables={"fits": table},
        table_titles={
            "fits": M("Every fitted distribution, best first", "Semua distribusi, yang terbaik dulu")
        },
        values={"best": best, "params": params, "n": n, "close": close, **extra},
        plotter=_fit_plot,
    )


# --------------------------------------------------------------------------------------------
# coverage
# --------------------------------------------------------------------------------------------


def _payment(loss: np.ndarray, d: float, u: float, alpha: float, franchise: bool) -> np.ndarray:
    capped = np.minimum(loss, u)
    if franchise:
        return np.asarray(np.where(loss > d, alpha * capped, 0.0))
    return np.asarray(alpha * np.maximum(capped - d, 0.0))


def _coverage_plot(result: CalcResult, ax: Any = None, **kwargs: Any) -> Any:
    plt = need_matplotlib()
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))
    v = result.values
    d, u, a = v["deductible"], v["limit"], v["coinsurance"]
    rv = frozen(v["dist"], v["params"])
    top = u * 1.3 if math.isfinite(u) else float(rv.ppf(0.99)) * (1 + v["inflation"])
    grid = np.linspace(0, max(top, d * 1.5, 1e-9), 400)
    ax.plot(grid, grid, color="#94a3b8", ls="--", label="loss")
    ax.plot(grid, _payment(grid, d, u, a, v["franchise"]), color="#2563eb", lw=2, label="payment")
    ax.set_xlabel("size of the loss (after inflation)")
    ax.set_ylabel("amount")
    ax.set_title(kwargs.get("title", "What the policy pays for each loss size"))
    ax.legend()
    return ax


def coverage(
    dist: Any,
    params: Any = None,
    *,
    deductible: float = 0.0,
    limit: float = math.inf,
    coinsurance: float = 1.0,
    inflation: float = 0.0,
    franchise: bool = False,
) -> CalcResult:
    """What a policy pays on average after a deductible, a limit, coinsurance and inflation.

    Parameters
    ----------
    dist : str or fit_losses result
        The loss distribution ("gamma", "lognormal", ...) or a fit_losses result (its best fit).
    params : dict or fit_losses result, optional
        The parameters, for example ``{"shape": 3, "scale": 2000}``; or a fit_losses result to use
        its fit of ``dist``.
    deductible : float, default 0
        The part of each loss the policyholder pays first (d).
    limit : float, default inf
        The largest loss the policy covers (u, the "maximum covered loss" of KPW and actuar):
        the most the policy ever pays is coinsurance x (limit - deductible).
    coinsurance : float, default 1
        The share of the covered amount the insurer pays (0 < coinsurance <= 1).
    inflation : float, default 0
        Growth of every loss before the policy applies, for example 0.1 for 10%.
    franchise : bool, default False
        True for a franchise deductible: once a loss is above the deductible, the whole loss is
        paid (not just the part above it).

    Returns
    -------
    CalcResult
        ``values`` has ``per_loss`` (expected payment per loss, zeros included), ``per_payment``
        (expected payment when something is paid), their variances, ``prob_payment``,
        ``ler`` (loss elimination ratio) and the limited expected values.

    Notes
    -----
    KPW Theorems 8.7 and 8.8: per loss
    E[Y] = coinsurance (1 + r) [E(X ^ u/(1+r)) - E(X ^ d/(1+r))] (plus coinsurance d S(d/(1+r)) for
    a franchise deductible), per payment E[Y] / S(d/(1+r)). Limited expected values match actuar's
    ``levexp``, ``levgamma``, ``levlnorm``, ``levweibull``, ``levpareto``, ``levllogis``; the means
    match integrating ``actuar::coverage``.

    Examples
    --------
    >>> from plainmetrics.loss_models import coverage
    >>> coverage("exponential", {"scale": 1000}, deductible=500).values["per_payment"]  # memoryless
    1000.0
    """
    func = "coverage"
    name, p = resolve(dist, params, func)
    d = _number(deductible, "deductible", func)
    u = _number(limit, "limit", func, inclusive=False, inf_ok=True)
    if u <= d:
        raise ValueError(f"{func}: the limit ({num(u)}) must be larger than the deductible ({num(d)}).")
    alpha = _number(coinsurance, "coinsurance", func, inclusive=False)
    if alpha > 1:
        raise ValueError(
            f"{func}: coinsurance is a share, so it must be at most 1 (for example 0.8 for 80%)."
        )
    r = _number(inflation, "inflation", func, low=-0.99)
    if not isinstance(franchise, (bool, np.bool_)):
        raise TypeError(f"{func}: franchise must be True or False.")
    rv = frozen(name, p)
    g = 1 + r
    ds, us = d / g, u / g

    def lev1(c: float) -> float:
        return float(lev(name, p, c, 1))

    def lev2(c: float) -> float:
        return float(lev(name, p, c, 2))

    s_d = float(rv.sf(ds)) if d > 0 else 1.0
    e_u, e_d = lev1(us), lev1(ds)
    e2_u, e2_d = lev2(us), lev2(ds)
    if franchise:
        per_loss = alpha * g * (e_u - e_d) + alpha * d * s_d
        second = alpha**2 * g**2 * (e2_u - e2_d + ds * ds * s_d)
    else:
        per_loss = alpha * g * (e_u - e_d)
        second = alpha**2 * g**2 * (e2_u - e2_d - 2 * ds * (e_u - e_d))
    var_loss = second - per_loss**2 if math.isfinite(second) else math.inf
    per_payment = per_loss / s_d if s_d > 0 else math.nan
    var_pay = second / s_d - per_payment**2 if (s_d > 0 and math.isfinite(second)) else math.inf
    mean_x = moment(name, p, 1)
    ler = e_d / mean_x if (math.isfinite(mean_x) and d > 0) else (0.0 if d == 0 else math.nan)
    expected_loss = g * mean_x
    values: dict[str, Any] = {
        "dist": name,
        "params": p,
        "deductible": d,
        "limit": u,
        "coinsurance": alpha,
        "inflation": r,
        "franchise": bool(franchise),
        "per_loss": per_loss,
        "per_payment": per_payment,
        "var_per_loss": var_loss,
        "var_per_payment": var_pay,
        "prob_payment": s_d,
        "ler": ler,
        "expected_loss": expected_loss,
        "lev_deductible": e_d,
        "lev_limit": e_u,
    }

    def sd(v: float) -> float:
        return math.sqrt(v) if math.isfinite(v) and v >= 0 else math.inf

    payments = pd.DataFrame(
        {
            "measure": ["expected payment", "variance", "standard deviation"],
            "per_loss": [per_loss, var_loss, sd(var_loss)],
            "per_payment": [per_payment, var_pay, sd(var_pay)],
        }
    )
    levs = pd.DataFrame(
        {
            "amount": [ds, us],
            "limited_mean": [e_d, e_u],
            "limited_second_moment": [e2_d, e2_u],
            "cdf": [float(rv.cdf(ds)), 1.0 if math.isinf(us) else float(rv.cdf(us))],
        }
    )
    tables: dict[str, pd.DataFrame] = {"payments": payments, "limited_expected_values": levs}
    titles = {
        "payments": M("Payments per loss and per payment", "Pembayaran per kerugian dan per pembayaran"),
        "limited_expected_values": M(
            "Limited expected values E[min(X, amount)] at the deductible and limit (before inflation)",
            "Nilai harapan terbatas E[min(X, jumlah)] pada deductible dan batas (sebelum inflasi)",
        ),
    }
    infl_msg = M("", "")
    if r != 0:
        if franchise:
            base = alpha * (lev1(u) - lev1(d)) + alpha * d * (float(rv.sf(d)) if d > 0 else 1.0)
        else:
            base = alpha * (lev1(u) - lev1(d))
        change = per_loss / base - 1 if base > 0 else math.nan
        values["per_loss_no_inflation"] = base
        values["inflation_effect"] = change
        tables["inflation"] = pd.DataFrame(
            {"inflation": [0.0, r], "expected_per_loss": [base, per_loss], "change": [0.0, change]}
        )
        titles["inflation"] = M("Effect of inflation", "Pengaruh inflasi")
        infl_msg = M(
            " Losses grow by {r}, but the expected payment per loss grows by {c}: {why}",
            " Kerugian naik {r}, tetapi pembayaran harapan per kerugian naik {c}: {why}",
            r=pct(r),
            c=pct(change),
            why=(
                M(
                    "more than the losses, because the deductible stays the same while losses grow (leverage).",
                    "lebih dari kerugian, karena deductible tetap sementara kerugian membesar (efek leverage).",
                )
                if change > r + 1e-12
                else M(
                    "less than the losses, because the limit caps the growth of the large losses.",
                    "kurang dari kerugian, karena batas polis menahan kenaikan kerugian besar.",
                )
                if change < r - 1e-12
                else M("the same as the losses.", "sama dengan kerugian.")
            ),
        )
    kind = M("franchise deductible", "deductible franchise") if franchise else M("deductible", "deductible")
    ler_msg = (
        M(
            " The deductible removes {ler} of the expected loss (the loss elimination ratio).",
            " Deductible menghapus {ler} dari kerugian harapan (loss elimination ratio).",
            ler=pct(ler),
        )
        if d > 0 and math.isfinite(ler)
        else M("", "")
    )
    return calc(
        name=M(
            "Coverage: deductible, limit and coinsurance", "Cakupan polis: deductible, batas dan koasuransi"
        ),
        key="coverage",
        works_out=M(
            "How much the insurer pays on average for each loss, and for each loss it actually pays for, after the "
            "{kind} ({d}), the limit ({u}), coinsurance ({a}) and inflation ({r}).",
            "Berapa rata-rata yang dibayar perusahaan asuransi untuk setiap kerugian, dan untuk setiap kerugian "
            "yang benar-benar dibayar, setelah {kind} ({d}), batas ({u}), koasuransi ({a}) dan inflasi ({r}).",
            kind=kind,
            d=money(d),
            u=money(u) if math.isfinite(u) else M("none", "tidak ada"),
            a=pct(alpha),
            r=pct(r),
        ),
        answer=M(
            "On average the policy pays {pl} per loss. Only {pp} of losses lead to a payment, and those payments "
            "average {pay}.",
            "Rata-rata polis membayar {pl} per kerugian. Hanya {pp} kerugian yang menghasilkan pembayaran, dan "
            "rata-rata pembayaran itu {pay}.",
            pl=money(per_loss),
            pp=pct(s_d),
            pay=money(per_payment),
        ),
        meaning=M(
            "A deductible is the part of each loss you pay yourself; a limit is the largest loss the policy covers. "
            "Without them the average loss is {el}.{ler}{infl}",
            "Deductible adalah bagian setiap kerugian yang Anda tanggung sendiri; batas adalah kerugian terbesar "
            "yang ditanggung polis. Tanpa keduanya rata-rata kerugian adalah {el}.{ler}{infl}",
            el=money(expected_loss),
            ler=ler_msg,
            infl=infl_msg,
        ),
        next_step=M(
            "Multiply the per-loss amount by the expected number of losses to get the pure premium, or use "
            "pm.aggregate_loss to see how much the yearly total can vary. result.plot() shows the payment for each "
            "loss size.",
            "Kalikan jumlah per kerugian dengan perkiraan banyaknya kerugian untuk mendapat premi murni, atau "
            "gunakan pm.aggregate_loss untuk melihat seberapa besar total tahunan bisa bervariasi. result.plot() "
            "menunjukkan pembayaran untuk setiap besar kerugian.",
        ),
        figures=[
            Figure(M("per loss", "per kerugian"), per_loss, money(per_loss)),
            Figure(M("per payment", "per pembayaran"), per_payment, money(per_payment)),
            Figure(M("chance of a payment", "peluang ada pembayaran"), s_d, pct(s_d)),
        ],
        tables=tables,
        table_titles=titles,
        values=values,
        plotter=_coverage_plot,
    )


# --------------------------------------------------------------------------------------------
# aggregate_loss
# --------------------------------------------------------------------------------------------

_FREQ = {"poisson": ("lambda",), "negbin": ("size", "prob"), "binomial": ("size", "prob")}
_FREQ_ALIASES = {
    "negative binomial": "negbin",
    "negativebinomial": "negbin",
    "nbinom": "negbin",
    "nb": "negbin",
    "binom": "binomial",
    "pois": "poisson",
}


def _frequency(frequency: Any, fp: Any, func: str) -> tuple[str, dict[str, float]]:
    if not isinstance(frequency, str):
        raise TypeError(f"{func}: frequency must be 'poisson', 'negbin' or 'binomial'.")
    f = frequency.strip().lower()
    f = _FREQ_ALIASES.get(f, f)
    if f not in _FREQ:
        raise ValueError(f"{func}: frequency must be 'poisson', 'negbin' or 'binomial'; got {frequency!r}.")
    if not isinstance(fp, Mapping):
        raise TypeError(
            f"{func}: give frequency_params as a dictionary, for example {{'lambda': 10}} for Poisson or "
            "{'size': 5, 'prob': 0.3} for negative binomial and binomial."
        )
    q = dict(fp)
    if f == "negbin" and "mean" in q and "prob" not in q and "size" in q:
        size = _number(q["size"], "size", func, inclusive=False)
        mean = _number(q.pop("mean"), "mean", func, inclusive=False)
        q["prob"] = size / (size + mean)
    if f == "poisson" and "mean" in q and "lambda" not in q:
        q["lambda"] = q.pop("mean")
    out: dict[str, float] = {}
    for k in _FREQ[f]:
        if k not in q:
            raise ValueError(f"{func}: the {f} frequency needs {', '.join(_FREQ[f])}; {k!r} is missing.")
        out[k] = _number(q[k], k, func, inclusive=False)
    extra = set(q) - set(out)
    if extra:
        raise ValueError(f"{func}: the {f} frequency has no parameter {sorted(extra)[0]!r}.")
    if f != "poisson" and out["prob"] >= 1:
        raise ValueError(f"{func}: prob is a probability, so it must be below 1.")
    if f == "binomial" and (out["size"] != round(out["size"]) or out["size"] > 1e7):
        raise ValueError(f"{func}: size of a binomial must be a whole number (up to 10 million).")
    if f == "poisson" and out["lambda"] > 1e7:
        raise ValueError(f"{func}: lambda is too large (over 10 million).")
    return f, out


def _freq_moments(f: str, q: Mapping[str, float]) -> tuple[float, float]:
    if f == "poisson":
        return q["lambda"], q["lambda"]
    if f == "negbin":
        r, p = q["size"], q["prob"]
        return r * (1 - p) / p, r * (1 - p) / p**2
    m, pr = q["size"], q["prob"]
    return m * pr, m * pr * (1 - pr)


def _nice_step(x: float) -> float:
    """Round a step down to 1, 2, 2.5 or 5 times a power of ten."""
    e = math.floor(math.log10(x))
    base = 10.0**e
    for m in (5.0, 2.5, 2.0, 1.0):
        if m * base <= x:
            return m * base
    return base  # pragma: no cover - x >= base always


def discretize(dist: str, p: Mapping[str, float], step: float, method: str, upper: float) -> np.ndarray:
    """Severity probabilities on 0, step, 2 step, ... (actuar::discretize); tail mass goes to the last point."""
    rv = frozen(dist, p)
    m = int(math.ceil(upper / step))
    if method == "rounding":
        edges = (np.arange(m) + 0.5) * step  # (j + 1/2) h for j = 0..m-1
        s = np.asarray(rv.sf(edges), dtype=float)
        f = np.empty(m)
        f[0] = 1.0 - s[0]
        f[1:] = s[:-1] - s[1:]
        f[-1] += s[-1]
    else:
        e = np.asarray(lev(dist, p, np.arange(m + 1) * step, 1), dtype=float)
        f = np.empty(m + 1)
        f[0] = 1.0 - e[1] / step
        f[1:-1] = (2 * e[1:-1] - e[:-2] - e[2:]) / step
        f[-1] = (e[-1] - e[-2]) / step  # = actuar's last value plus the tail mass S(m h)
    return np.clip(f, 0.0, None)


def panjer(f: np.ndarray, frequency: str, q: Mapping[str, float], tol: float = 1e-10) -> np.ndarray:
    """Panjer recursion for the (a, b, 0) class (KPW 9.6); stops when 1 - tol of the mass is reached."""
    f0 = float(f[0])
    if frequency == "poisson":
        a, b = 0.0, q["lambda"]
        g0 = math.exp(q["lambda"] * (f0 - 1))
    elif frequency == "negbin":
        a = 1 - q["prob"]
        b = (q["size"] - 1) * a
        g0 = math.exp(-q["size"] * math.log1p(-a / q["prob"] * (f0 - 1)))
    else:
        pr = q["prob"]
        a = pr / (pr - 1)
        b = -(q["size"] + 1) * a
        g0 = math.exp(q["size"] * math.log1p(pr * (f0 - 1)))
    if g0 <= 1e-300:
        raise ValueError(
            "aggregate_loss: the chance of a total of 0 is too small for the Panjer recursion to start (too many "
            "claims). Use method='simulation', or a larger step."
        )
    m = f.size
    f1 = f[1:]
    jf = np.arange(1, m) * f1
    denom = 1 - a * f0
    g = np.zeros(MAX_GRID)
    g[0] = g0
    total = g0
    k = 0
    while total < 1 - tol and k < MAX_GRID - 1:
        k += 1
        kk = min(k, m - 1)
        prev = g[k - 1 :: -1][:kk]
        g[k] = (a * float(f1[:kk] @ prev) + b / k * float(jf[:kk] @ prev)) / denom
        total += g[k]
    return np.clip(g[: k + 1], 0.0, None)


def discrete_var(x: np.ndarray, probs: np.ndarray, level: float) -> float:
    """Smallest x with F(x) >= level (actuar::VaR on an aggregateDist)."""
    cdf = np.minimum(np.cumsum(probs), 1.0)
    idx = int(np.searchsorted(cdf, level, side="left"))
    return float(x[min(idx, x.size - 1)])


def discrete_tvar(x: np.ndarray, probs: np.ndarray, level: float) -> float:
    """E[S | S > VaR] (actuar::CTE on an aggregateDist)."""
    v = discrete_var(x, probs, level)
    pos = x > v
    mass = float(np.sum(probs[pos]))
    return float(np.sum(x[pos] * probs[pos]) / mass) if mass > 0 else math.nan


def empirical_var(sample: np.ndarray, level: float) -> float:
    """Smallest value with empirical F >= level (R quantile type 1)."""
    s = np.sort(sample)
    k = math.ceil(level * s.size - 1e-9)
    return float(s[min(max(k, 1), s.size) - 1])


def empirical_tvar(sample: np.ndarray, level: float) -> float:
    v = empirical_var(sample, level)
    above = sample[sample > v]
    return float(np.mean(above)) if above.size else math.nan


def check_levels(levels: Any, func: str) -> list[float]:
    if isinstance(levels, (int, float)) and not isinstance(levels, bool):
        levels = [levels]
    try:
        out = [float(v) for v in levels]
    except (TypeError, ValueError):
        raise TypeError(
            f"{func}: levels must be numbers between 0 and 1, for example (0.95, 0.99)."
        ) from None
    if not out or len(out) > 50 or any(not (0 < v < 1) for v in out):
        raise ValueError(f"{func}: give 1 to 50 levels, each strictly between 0 and 1 (for example 0.99).")
    return out


def check_seed(seed: Any, func: str) -> int:
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise TypeError(f"{func}: seed must be a whole number of 0 or more.")
    return int(seed)


def check_n(n: Any, func: str, low: int = 1000) -> int:
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
        raise TypeError(f"{func}: n (the number of simulations) must be a whole number.")
    if n < low or n > MAX_DRAWS:
        raise ValueError(f"{func}: n must be between {low:,} and {MAX_DRAWS:,}; got {int(n):,}.")
    return int(n)


def _aggregate_plot(result: CalcResult, ax: Any = None, **kwargs: Any) -> Any:
    plt = need_matplotlib()
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))
    v = result.values
    if v["method"] == "panjer":
        x, pr = np.asarray(v["x"]), np.asarray(v["probs"])
        ax.plot(x, np.minimum(np.cumsum(pr), 1.0), color="#2563eb", lw=2)
        ax.set_ylabel("chance the total is at or below")
    else:
        ax.hist(np.asarray(v["sample"]), bins=80, color="#93c5fd", density=True)
        ax.set_ylabel("density")
    for lv, var in zip(v["levels"], v["var"], strict=True):
        ax.axvline(var, color="#b91c1c", ls=":", lw=1)
        ax.text(var, ax.get_ylim()[1] * 0.95, f" VaR {lv:g}", rotation=90, va="top", fontsize=8)
    ax.set_xlabel("total of all claims")
    ax.set_title(kwargs.get("title", "Distribution of the total claims"))
    return ax


def aggregate_loss(
    frequency: str = "poisson",
    frequency_params: Any = None,
    severity: Any = "gamma",
    severity_params: Any = None,
    *,
    method: str = "panjer",
    step: float | None = None,
    discretization: str = "unbiased",
    levels: Any = (0.9, 0.95, 0.99, 0.995),
    retention: Any = None,
    n: int = 100_000,
    seed: int = DEFAULT_SEED,
) -> CalcResult:
    """The distribution of the total claims S = X1 + ... + XN (collective risk model).

    Parameters
    ----------
    frequency : {"poisson", "negbin", "binomial"}
        How many claims there are (N).
    frequency_params : dict
        ``{"lambda": 10}`` for Poisson; ``{"size": r, "prob": p}`` (R's parameters) for the negative
        binomial (or ``{"size": r, "mean": m}``) and the binomial.
    severity : str or fit_losses result
        The size of each claim (X), for example "gamma", or a fit_losses result.
    severity_params : dict or fit_losses result, optional
        Its parameters (not needed with a fit_losses result).
    method : {"panjer", "simulation"}
        Panjer recursion on a discretised severity (exact up to the step), or simulation.
    step : float, optional
        The width of the grid for the Panjer method; chosen for you when left out.
    discretization : {"unbiased", "rounding"}
        How the claim size is put on the grid: "unbiased" keeps the mean exactly (local moment
        matching); "rounding" puts each probability on the nearest grid point.
    levels : sequence of float
        Levels for VaR and TVaR.
    retention : float or list, optional
        Stop-loss retentions d for the premium E[(S - d)+]; the mean of S when left out.
    n : int, default 100,000
        Number of simulated years (method="simulation").
    seed : int
        Random seed, so a simulation repeats exactly.

    Returns
    -------
    CalcResult
        ``values`` has the exact ``mean`` and ``variance`` of S, the ``var`` and ``tvar`` lists, and the
        distribution (``x`` and ``probs`` for Panjer; ``sample`` for simulation). Tables: ``moments``,
        ``risk`` and ``stop_loss``.

    Notes
    -----
    Matches ``actuar::aggregateDist(method = "recursive")`` on ``actuar::discretize(method = "unbiased"
    or "rounding")``, with ``VaR`` and ``CTE`` of that object. The only difference: the severity mass
    beyond the last grid point (below 1e-12 by default) is kept at the last point instead of dropped.

    Examples
    --------
    >>> from plainmetrics.loss_models import aggregate_loss
    >>> aggregate_loss("poisson", {"lambda": 10}, "gamma", {"shape": 2, "scale": 1.0}, step=0.5).values["var"]
    [30.5, 34.0, 41.0, 43.5]
    """
    func = "aggregate_loss"
    if frequency_params is None:
        raise ValueError(f"{func}: give frequency_params, for example {{'lambda': 10}} for 10 claims a year.")
    f, q = _frequency(frequency, frequency_params, func)
    name, p = resolve(severity, severity_params, func)
    if not isinstance(method, str) or method.lower() not in ("panjer", "simulation", "recursive"):
        raise ValueError(f"{func}: method must be 'panjer' or 'simulation'.")
    method = "panjer" if method.lower() in ("panjer", "recursive") else "simulation"
    if discretization not in ("unbiased", "rounding"):
        raise ValueError(f"{func}: discretization must be 'unbiased' or 'rounding'.")
    lv = check_levels(levels, func)
    seed = check_seed(seed, func)
    en, vn = _freq_moments(f, q)
    ex, ex2 = moment(name, p, 1), moment(name, p, 2)
    mean_s = en * ex
    var_s = en * (ex2 - ex * ex) + vn * ex * ex if math.isfinite(ex2) else math.inf
    rv = frozen(name, p)
    values: dict[str, Any] = {
        "method": method,
        "frequency": f,
        "frequency_params": q,
        "severity": name,
        "severity_params": p,
        "mean": mean_s,
        "variance": var_s,
        "levels": lv,
    }
    notes: list[Msg] = []
    if method == "panjer":
        if step is None:
            spread = (
                mean_s + 10 * math.sqrt(var_s) if math.isfinite(var_s) else float(rv.isf(1e-6)) * max(en, 1.0)
            )
            # Fine enough for the claim sizes, but coarse enough that the grid reaches far into the tail.
            h = _nice_step(max(min(spread / 4000, float(rv.median()) / 20), spread / (MAX_GRID // 2)))
        else:
            h = _number(step, "step", func, inclusive=False)
        upper = float(rv.isf(1e-12))
        capped = not math.isfinite(upper) or upper / h > MAX_GRID - 1
        if capped:
            upper = h * (MAX_GRID - 1)  # the last severity point must fit on the aggregate grid
            notes.append(
                M(
                    "Claims this heavy-tailed go beyond the grid; the rare claims above {u} are counted at {u}.",
                    "Klaim dengan ekor seberat ini melewati grid; klaim langka di atas {u} dihitung sebesar {u}.",
                    u=money(upper),
                )
            )
        fx = discretize(name, p, h, discretization, upper)
        gs = panjer(fx, f, q)
        missing = 1.0 - float(np.sum(gs))
        if capped and gs.size >= MAX_GRID and 0 < missing < 1e-4:
            gs[-1] += missing  # the rare totals beyond the grid are counted at its end, as the claims are
        elif gs.size >= MAX_GRID and missing > 1e-6:
            raise ValueError(
                f"{func}: the grid of {MAX_GRID:,} points covers only {pct(float(np.sum(gs)), 4)} of the total. "
                "Use a larger step, or method='simulation'."
            )
        xs = np.arange(gs.size) * h
        var = [discrete_var(xs, gs, a) for a in lv]
        tvar = [discrete_tvar(xs, gs, a) for a in lv]
        mean_c = float(xs @ gs)
        var_c = float((xs * xs) @ gs) - mean_c**2
        values.update(x=xs, probs=gs, step=h, discretization=discretization, severity_probs=fx)

        def stop_loss(dd: float) -> float:
            return float(np.maximum(xs - dd, 0.0) @ gs)

        how = M(
            "the Panjer recursion with claim sizes on a grid of width {h} ({disc} method)",
            "rekursi Panjer dengan besar klaim pada grid selebar {h} (metode {disc})",
            h=num(h),
            disc=discretization,
        )
    else:
        nsim = check_n(n, func)
        if en * nsim > MAX_DRAWS:
            raise ValueError(
                f"{func}: {nsim:,} years x {num(en)} claims a year is more than {MAX_DRAWS:,} claim draws. "
                "Use a smaller n."
            )
        rng = np.random.default_rng(seed)
        if f == "poisson":
            counts = rng.poisson(q["lambda"], nsim)
        elif f == "negbin":
            counts = rng.negative_binomial(q["size"], q["prob"], nsim)
        else:
            counts = rng.binomial(int(q["size"]), q["prob"], nsim)
        total = int(counts.sum())
        if total > MAX_DRAWS:
            raise ValueError(f"{func}: the simulation needs too many claim draws; use a smaller n.")
        claims = np.asarray(rv.rvs(size=total, random_state=rng), dtype=float)
        sample = np.bincount(np.repeat(np.arange(nsim), counts), weights=claims, minlength=nsim)
        var = [empirical_var(sample, a) for a in lv]
        tvar = [empirical_tvar(sample, a) for a in lv]
        mean_c = float(np.mean(sample))
        var_c = float(np.var(sample, ddof=1))
        values.update(
            sample=sample, n=nsim, seed=seed, mean_se=float(np.std(sample, ddof=1) / math.sqrt(nsim))
        )

        def stop_loss(dd: float) -> float:
            return float(np.mean(np.maximum(sample - dd, 0.0)))

        how = M("{n} simulated years", "{n} tahun simulasi", n=f"{nsim:,}")
    if retention is None:
        rets = [mean_s]
    elif np.ndim(retention) == 0:
        rets = [_number(retention, "retention", func)]
    else:
        rets = [_number(r, "retention", func) for r in retention]
        if not rets or len(rets) > 50:
            raise ValueError(f"{func}: give 1 to 50 retentions.")
    sl = [stop_loss(r) for r in rets]
    values.update(
        var=var, tvar=tvar, retention=rets, stop_loss=sl, mean_computed=mean_c, variance_computed=var_c
    )
    moments = pd.DataFrame(
        {
            "measure": ["mean", "variance", "standard deviation"],
            "exact": [mean_s, var_s, math.sqrt(var_s)],
            "computed": [mean_c, var_c, math.sqrt(max(var_c, 0.0))],
        }
    )
    risk = pd.DataFrame({"level": lv, "var": var, "tvar": tvar})
    stop = pd.DataFrame({"retention": rets, "stop_loss_premium": sl})
    top = len(lv) - 1
    note_msg = M(" {n}", " {n}", n=join(notes)) if notes else M("", "")
    return calc(
        name=M("Aggregate loss (total claims)", "Kerugian agregat (total klaim)"),
        key="aggregate_loss",
        works_out=M(
            "The chances for the total of all claims in a period, when both the number of claims ({f}) and their "
            "sizes ({s}) are random, using {how}.",
            "Peluang untuk total semua klaim dalam satu periode, ketika banyaknya klaim ({f}) maupun besarnya "
            "({s}) acak, memakai {how}.",
            f=f,
            s=DISTRIBUTIONS[name].label,
            how=how,
        ),
        answer=M(
            "The total averages {m} (standard deviation {sd}). In 1 year out of {k} it is above {v} (VaR at {lv}), "
            "and in those bad years it averages {t} (TVaR).",
            "Rata-rata total {m} (simpangan baku {sd}). Dalam 1 dari {k} tahun total melewati {v} (VaR pada {lv}), "
            "dan pada tahun-tahun buruk itu rata-ratanya {t} (TVaR).",
            m=money(mean_s),
            sd=money(math.sqrt(var_s)),
            k=num(1 / (1 - lv[top]), 0),
            v=money(var[top]),
            lv=pct(lv[top]),
            t=money(tvar[top]),
        ),
        meaning=M(
            "VaR (value at risk) is a line the total stays under in most years, for example 99 years out of 100. "
            "TVaR (tail value at risk) is the average of the years that cross that line, so it also tells how bad "
            "the bad years are. The stop-loss premium E[(S - d)+] is what a reinsurer would expect to pay for the "
            "part of the total above d ({sl} above {d}).{notes}",
            "VaR (value at risk) adalah batas yang tidak dilewati total pada kebanyakan tahun, misalnya 99 dari 100 "
            "tahun. TVaR (tail value at risk) adalah rata-rata tahun yang melewati batas itu, jadi juga "
            "menunjukkan seberapa buruk tahun-tahun buruk. Premi stop-loss E[(S - d)+] adalah perkiraan yang "
            "dibayar reasuradur untuk bagian total di atas d ({sl} di atas {d}).{notes}",
            sl=money(sl[0]),
            d=money(rets[0]),
            notes=note_msg,
        ),
        next_step=M(
            "Hold capital of at least the VaR or TVaR you are comfortable with. Compare with pm.risk_measures(result), "
            "and check how long the surplus lasts with pm.ruin_probability. result.plot() draws the distribution.",
            "Siapkan modal minimal sebesar VaR atau TVaR yang Anda anggap aman. Bandingkan dengan "
            "pm.risk_measures(result), dan periksa ketahanan dana surplus dengan pm.ruin_probability. result.plot() "
            "menggambar distribusinya.",
        ),
        figures=[
            Figure(M("mean total", "rata-rata total"), mean_s, money(mean_s)),
            Figure(M("VaR {lv}", "VaR {lv}", lv=pct(lv[top])), var[top], money(var[top])),
            Figure(M("TVaR {lv}", "TVaR {lv}", lv=pct(lv[top])), tvar[top], money(tvar[top])),
        ],
        tables={"moments": moments, "risk": risk, "stop_loss": stop},
        table_titles={
            "moments": M(
                "Mean and spread: exact versus computed", "Rata-rata dan sebaran: eksak dan terhitung"
            ),
            "risk": M("Value at risk and tail value at risk", "Value at risk dan tail value at risk"),
            "stop_loss": M("Stop-loss premiums E[(S - d)+]", "Premi stop-loss E[(S - d)+]"),
        },
        values=values,
        plotter=_aggregate_plot,
    )
