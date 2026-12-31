"""Risk theory: VaR and TVaR, dependence between risks (copulas) and the chance of ruin (added in 0.5.0).

One call each, following Klugman, Panjer & Willmot, *Loss Models* (chapters 3, 11 and the
ruin-theory chapters) and Nelsen, *An Introduction to Copulas*:

- :func:`risk_measures` - value at risk (VaR) and tail value at risk (TVaR) from data, from a
  distribution (closed forms) or from an :func:`~plainmetrics.loss_models.aggregate_loss` result.
- :func:`copula_sum` - how much riskier the total of two risks is when they move together: a
  copula fitted by Kendall's tau, simulated, against independence and perfect dependence.
- :func:`ruin_probability` - the chance that an insurer's surplus ever drops below zero
  (Cramer-Lundberg model): the adjustment coefficient, the Lundberg bound, exact values for
  exponential and Erlang claims, and a finite-horizon simulation.

The numbers are checked against R (actuar 3.3-4: ``VaR``, ``CTE``, ``adjCoef``, ``ruin``) and
textbook formulas in ``tests/test_risk_theory.py``; the R script is ``tests/reference/risk_theory.R``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from scipy import integrate, linalg, optimize, special, stats

from ._calc import CalcResult, Figure, M, add_columns, calc, money, need_matplotlib, num, pct
from .loss_models import (
    DEFAULT_SEED,
    DISTRIBUTIONS,
    MAX_DRAWS,
    _number,
    as_numbers,
    check_levels,
    check_n,
    check_params,
    check_seed,
    discrete_tvar,
    discrete_var,
    dist_name,
    empirical_tvar,
    empirical_var,
    frozen,
    lev,
    moment,
    resolve,
)

__all__ = ["risk_measures", "copula_sum", "ruin_probability"]

add_columns(
    {
        "level": "tingkat",
        "var": "var",
        "tvar": "tvar",
        "dependence": "ketergantungan",
        "mean": "rata_rata",
        "family": "keluarga",
        "kendall_tau": "tau_kendall",
        "theta": "theta",
        "lower_tail": "ekor_bawah",
        "upper_tail": "ekor_atas",
        "initial_surplus": "surplus_awal",
        "lundberg_bound": "batas_lundberg",
        "exact": "eksak",
        "simulated": "simulasi",
        "se": "galat_baku",
    }
)

_PLAIN = M(
    "VaR at 99% is the amount the loss stays below 99 times out of 100. TVaR at 99% is the average of the worst 1 "
    "time in 100, so it says how bad things get once they are bad.",
    "VaR pada 99% adalah jumlah yang tidak dilewati kerugian 99 dari 100 kali. TVaR pada 99% adalah rata-rata 1 "
    "kejadian terburuk dari 100, jadi menunjukkan seberapa parah keadaan ketika sudah buruk.",
)


# --------------------------------------------------------------------------------------------
# risk_measures
# --------------------------------------------------------------------------------------------


def _closed_form(dist: str, p: dict[str, float], a: float) -> tuple[float, float]:
    """VaR and TVaR = E[X | X > VaR] of a continuous distribution (KPW 3.5)."""
    z = float(stats.norm.ppf(a))
    if dist == "normal":
        mu, s = p["mean"], p["sd"]
        return mu + s * z, mu + s * float(stats.norm.pdf(z)) / (1 - a)
    if dist == "lognormal":
        mu, s = p["meanlog"], p["sdlog"]
        return math.exp(mu + s * z), math.exp(mu + s * s / 2) * float(stats.norm.cdf(s - z)) / (1 - a)
    if dist == "exponential":
        v = -p["scale"] * math.log1p(-a)
        return v, v + p["scale"]
    if dist == "pareto":
        al, th = p["shape"], p["scale"]
        v = th * ((1 - a) ** (-1 / al) - 1)
        return v, v + (v + th) / (al - 1) if al > 1 else math.inf
    # Any other distribution: TVaR = VaR + (E[X] - E[min(X, VaR)]) / (1 - a), with exact limited means.
    v = float(frozen(dist, p).ppf(a))
    mean = moment(dist, p, 1)
    return v, v + (mean - float(lev(dist, p, v, 1))) / (1 - a) if math.isfinite(mean) else math.inf


def _risk_plot(result: CalcResult, ax: Any = None, **kwargs: Any) -> Any:
    plt = need_matplotlib()
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))
    v = result.values
    if v["source"] == "data":
        ax.hist(np.asarray(v["sample"]), bins=60, color="#93c5fd", density=True)
    elif v["source"] == "distribution":
        dist, p = v["dist"], v["params"]
        rv = stats.norm(p["mean"], p["sd"]) if dist == "normal" else frozen(dist, p)
        lo = float(rv.ppf(0.001))
        hi = float(rv.ppf(max(v["levels"]) + (1 - max(v["levels"])) * 0.8))
        grid = np.linspace(lo, hi, 400)
        ax.plot(grid, rv.pdf(grid), color="#2563eb", lw=2)
    else:
        x, pr = np.asarray(v["x"]), np.asarray(v["probs"])
        ax.plot(x, pr, color="#2563eb")
    for lv, var, tv in zip(v["levels"], v["var"], v["tvar"], strict=True):
        ax.axvline(var, color="#b91c1c", ls=":", lw=1)
        if math.isfinite(tv):
            ax.axvline(tv, color="#7c3aed", ls="--", lw=1)
        ax.text(var, ax.get_ylim()[1] * 0.95, f" {lv:g}", rotation=90, va="top", fontsize=8)
    ax.set_xlabel("loss")
    ax.set_title(kwargs.get("title", "VaR (dotted red) and TVaR (dashed purple)"))
    return ax


def risk_measures(
    losses_or_dist: Any,
    params: Any = None,
    *,
    levels: Any = (0.9, 0.95, 0.99, 0.995),
) -> CalcResult:
    """Value at risk (VaR) and tail value at risk (TVaR) at several levels.

    Parameters
    ----------
    losses_or_dist : list, array, Series, str or CalcResult
        Losses (data); or a distribution name ("normal", "lognormal", "exponential", "pareto",
        "gamma", "weibull", "loglogistic") with ``params``; or a result of ``fit_losses`` (its best
        fit) or ``aggregate_loss`` (its distribution of the total).
    params : dict or fit_losses result, optional
        The distribution's parameters, for example ``{"mean": 100, "sd": 15}`` for "normal".
    levels : sequence of float
        The confidence levels, each between 0 and 1.

    Returns
    -------
    CalcResult
        ``values["var"]`` and ``values["tvar"]`` (one per level); the ``risk`` table.

    Notes
    -----
    VaR_p is the smallest x with F(x) >= p (for data: R's ``quantile(type = 1)``). TVaR_p is
    E[X | X > VaR_p] (KPW section 3.5; actuar's ``CTE``). Closed forms: normal mu + sigma phi(z)/(1-p);
    lognormal exp(mu + sigma^2/2) Phi(sigma - z)/(1-p); exponential VaR + theta; Pareto (Lomax)
    VaR + (VaR + theta)/(alpha - 1). Other distributions use TVaR = VaR + (E[X] - E[X ^ VaR])/(1 - p).
    On an aggregate_loss result the numbers equal ``actuar::VaR`` and ``actuar::CTE``.

    Examples
    --------
    >>> from plainmetrics.risk_theory import risk_measures
    >>> [round(t, 2) for t in risk_measures("exponential", {"scale": 1000}, levels=0.99).values["tvar"]]
    [5605.17]
    """
    func = "risk_measures"
    lv = check_levels(levels, func)
    values: dict[str, Any] = {"levels": lv}
    if isinstance(losses_or_dist, CalcResult) and losses_or_dist.key == "aggregate_loss":
        if params is not None:
            raise ValueError(f"{func}: with an aggregate_loss result, leave params out.")
        av = losses_or_dist.values
        if av["method"] == "panjer":
            xs, pr = np.asarray(av["x"]), np.asarray(av["probs"])
            var = [discrete_var(xs, pr, a) for a in lv]
            tvar = [discrete_tvar(xs, pr, a) for a in lv]
            mean = float(xs @ pr)
            values.update(source="aggregate", x=xs, probs=pr)
        else:
            sample = np.asarray(av["sample"])
            var = [empirical_var(sample, a) for a in lv]
            tvar = [empirical_tvar(sample, a) for a in lv]
            mean = float(np.mean(sample))
            values.update(source="data", sample=sample)
        what = M("the total claims from aggregate_loss", "total klaim dari aggregate_loss")
    elif isinstance(losses_or_dist, (str, CalcResult)):
        if isinstance(losses_or_dist, str) and losses_or_dist.strip().lower() in (
            "normal",
            "norm",
            "gaussian",
        ):
            if not isinstance(params, Mapping) or set(params) != {"mean", "sd"}:
                raise ValueError(f"{func}: the normal distribution needs params={{'mean': ..., 'sd': ...}}.")
            mu = _number(params["mean"], "the normal mean", func, low=-math.inf)
            sd = _number(params["sd"], "the normal sd", func, inclusive=False)
            dist, p = "normal", {"mean": mu, "sd": sd}
            mean = mu
            label = M("normal", "normal")
        else:
            dist, p = resolve(losses_or_dist, params, func)
            mean = moment(dist, p, 1)
            label = DISTRIBUTIONS[dist].label
        pairs = [_closed_form(dist, p, a) for a in lv]
        var = [v for v, _ in pairs]
        tvar = [t for _, t in pairs]
        values.update(source="distribution", dist=dist, params=p)
        what = M("the {d} distribution", "distribusi {d}", d=label)
    else:
        sample = as_numbers(losses_or_dist, func)
        if sample.size < 10:
            raise ValueError(
                f"{func}: needs at least 10 losses for data-based VaR and TVaR; got {sample.size}."
            )
        if params is not None:
            raise ValueError(f"{func}: params is only for a distribution name; leave it out for data.")
        var = [empirical_var(sample, a) for a in lv]
        tvar = [empirical_tvar(sample, a) for a in lv]
        mean = float(np.mean(sample))
        values.update(source="data", sample=sample)
        what = M("{n} observed losses", "{n} kerugian teramati", n=f"{sample.size:,}")
    values.update(var=var, tvar=tvar, mean=mean)
    top = len(lv) - 1
    thin = values["source"] == "data" and any(not math.isfinite(t) for t in tvar)
    caution = (
        M(
            "At the highest level no loss is above the VaR, so TVaR cannot be worked out from these data (n/a); "
            "collect more data or fit a distribution with pm.fit_losses.",
            "Pada tingkat tertinggi tidak ada kerugian di atas VaR, jadi TVaR tidak bisa dihitung dari data ini "
            "(n/a); kumpulkan lebih banyak data atau cocokkan distribusi dengan pm.fit_losses.",
        )
        if thin
        else M(
            "TVaR is always at least as big as VaR; a big gap between them means a heavy tail (rare, very large "
            "losses).",
            "TVaR selalu minimal sebesar VaR; selisih yang besar berarti ekor yang berat (kerugian langka yang "
            "sangat besar).",
        )
    )
    return calc(
        name=M("Value at risk and tail value at risk", "Value at risk dan tail value at risk"),
        key="risk_measures",
        works_out=M(
            "How big the loss can get at several levels of confidence, for {what}.",
            "Seberapa besar kerugian bisa terjadi pada beberapa tingkat keyakinan, untuk {what}.",
            what=what,
        ),
        answer=M(
            "VaR at {lv} is {v}: the loss is above it only {k} time in {n}. When it is, it averages {t} (TVaR).",
            "VaR pada {lv} adalah {v}: kerugian melewatinya hanya {k} dari {n} kali. Saat itu terjadi, "
            "rata-ratanya {t} (TVaR).",
            lv=pct(lv[top]),
            v=money(var[top]),
            k=1,
            n=num(1 / (1 - lv[top]), 0),
            t=money(tvar[top]),
        ),
        meaning=M("{plain} {caution}", "{plain} {caution}", plain=_PLAIN, caution=caution),
        next_step=M(
            "Use TVaR rather than VaR to set aside money for bad years, because it looks at how bad the bad years "
            "are. To see how two risks add up when they move together, use pm.copula_sum.",
            "Gunakan TVaR, bukan VaR, untuk menyisihkan dana bagi tahun-tahun buruk, karena TVaR melihat seberapa "
            "parah tahun-tahun buruk itu. Untuk melihat bagaimana dua risiko bertambah ketika bergerak bersama, "
            "gunakan pm.copula_sum.",
        ),
        figures=[
            Figure(M("mean", "rata-rata"), mean, money(mean)),
            Figure(M("VaR {lv}", "VaR {lv}", lv=pct(lv[top])), var[top], money(var[top])),
            Figure(M("TVaR {lv}", "TVaR {lv}", lv=pct(lv[top])), tvar[top], money(tvar[top])),
        ],
        tables={"risk": pd.DataFrame({"level": lv, "var": var, "tvar": tvar})},
        table_titles={"risk": M("VaR and TVaR at each level", "VaR dan TVaR pada setiap tingkat")},
        values=values,
        warning=True if thin else None,
        plotter=_risk_plot,
    )


# --------------------------------------------------------------------------------------------
# copula_sum
# --------------------------------------------------------------------------------------------

FAMILIES = ("gaussian", "t", "clayton", "gumbel", "frank")


def frank_tau(theta: float) -> float:
    """Kendall's tau of the Frank copula: 1 + 4 (D1(theta) - 1) / theta (Nelsen, example 5.4)."""
    if abs(theta) < 1e-4:  # series tau = theta/9 - theta^3/900 avoids 0/0
        return theta / 9 - theta**3 / 900

    def g(t: float) -> float:
        return t / math.expm1(t) - 1.0 if t != 0 else 0.0

    val, _ = integrate.quad(g, 0.0, theta, epsabs=0, epsrel=1e-12, limit=200)
    return 1.0 + 4.0 * float(val) / (theta * theta)


def theta_from_tau(family: str, tau: float) -> float:
    """The copula parameter with the given Kendall's tau (Nelsen, tables 4.1 and 5.1)."""
    if family in ("gaussian", "t"):
        return math.sin(math.pi * tau / 2)
    if family == "clayton":
        return 2 * tau / (1 - tau)
    if family == "gumbel":
        return 1 / (1 - tau)
    if abs(tau) < 1e-12:
        return 0.0
    hi = 1.0
    while frank_tau(math.copysign(hi, tau)) * math.copysign(1, tau) < abs(tau):
        hi *= 2
    lo = hi / 2 if hi > 1 else 0.0
    a, b = sorted((math.copysign(lo, tau), math.copysign(hi, tau)))
    return float(optimize.brentq(lambda th: frank_tau(th) - tau, a, b, xtol=1e-14, rtol=1e-14))


def tail_dependence(family: str, theta: float, df: float) -> tuple[float, float]:
    """(lower, upper) tail dependence coefficients."""
    if family == "t":
        lam = (
            2 * float(stats.t.cdf(-math.sqrt((df + 1) * (1 - theta) / (1 + theta)), df + 1))
            if theta < 1
            else 1.0
        )
        return lam, lam
    if family == "clayton":
        return 2 ** (-1 / theta), 0.0
    if family == "gumbel":
        return 0.0, 2 - 2 ** (1 / theta)
    return 0.0, 0.0


def simulate_copula(
    family: str, theta: float, n: int, rng: np.random.Generator, df: float = 4.0
) -> np.ndarray:
    """n pairs (u, v) from the copula, exact methods only (Nelsen; Marshall-Olkin; Kanter)."""
    if family in ("gaussian", "t"):
        z1 = rng.standard_normal(n)
        z2 = theta * z1 + math.sqrt(max(1 - theta * theta, 0.0)) * rng.standard_normal(n)
        if family == "gaussian":
            return np.column_stack([special.ndtr(z1), special.ndtr(z2)])
        w = np.sqrt(rng.chisquare(df, n) / df)
        return np.column_stack([stats.t.cdf(z1 / w, df), stats.t.cdf(z2 / w, df)])
    if family == "clayton":  # Marshall-Olkin with a gamma frailty
        v = rng.gamma(1 / theta, 1.0, n)
        e = rng.exponential(1.0, (n, 2))
        return np.asarray((1 + e / v[:, None]) ** (-1 / theta))
    if family == "gumbel":  # Marshall-Olkin with a positive stable frailty (Kanter's representation)
        if theta == 1:
            return rng.random((n, 2))
        al = 1 / theta
        ang = rng.uniform(0, math.pi, n)
        w = rng.exponential(1.0, n)
        v = np.sin(al * ang) / np.sin(ang) ** (1 / al) * (np.sin((1 - al) * ang) / w) ** ((1 - al) / al)
        e = rng.exponential(1.0, (n, 2))
        return np.asarray(np.exp(-((e / v[:, None]) ** al)))
    # Frank: exact conditional inversion.
    u = rng.random(n)
    if theta == 0:
        return np.column_stack([u, rng.random(n)])
    w = rng.random(n)
    em = math.expm1(-theta)
    v = -np.log1p(w * em / (w + (1 - w) * np.exp(-theta * u))) / theta
    return np.column_stack([u, np.clip(v, 0.0, 1.0)])


def _margin(spec: Any, func: str, which: str) -> tuple[str, dict[str, float]]:
    if isinstance(spec, CalcResult):
        return resolve(spec, None, func)
    if isinstance(spec, (tuple, list)) and len(spec) == 2:
        name = dist_name(spec[0], func)
        if isinstance(spec[1], CalcResult):
            return resolve(name, spec[1], func)
        return name, check_params(name, spec[1], func)
    raise TypeError(
        f"{func}: each margin ({which}) must be a fit_losses result or a pair like ('gamma', {{'shape': 2, "
        "'scale': 1000})."
    )


def _quantiles(u: np.ndarray, margin: Any) -> np.ndarray:
    if isinstance(margin, np.ndarray):
        s = margin  # already sorted data: inverse of the empirical cdf
        idx = np.clip(np.ceil(u * s.size).astype(int) - 1, 0, s.size - 1)
        return np.asarray(s[idx])
    name, p = margin
    return np.asarray(frozen(name, p).ppf(u), dtype=float)


def _copula_plot(result: CalcResult, ax: Any = None, **kwargs: Any) -> Any:
    plt = need_matplotlib()
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 5))
    uv = np.asarray(result.values["uv_preview"])
    ax.scatter(uv[:, 0], uv[:, 1], s=4, alpha=0.4, color="#2563eb")
    ax.set_xlabel("risk 1 (rank, 0 to 1)")
    ax.set_ylabel("risk 2 (rank, 0 to 1)")
    ax.set_title(
        kwargs.get("title", f"{result.values['family']} copula, Kendall's tau = {result.values['tau']:.2f}")
    )
    return ax


def copula_sum(
    x: Any = None,
    y: Any = None,
    *,
    family: str = "gaussian",
    marginals: Any = None,
    tau: float | None = None,
    df: float = 4.0,
    levels: Any = (0.95, 0.99),
    n: int = 100_000,
    seed: int = DEFAULT_SEED,
) -> CalcResult:
    """VaR and TVaR of the total of two dependent risks, with a copula fitted by Kendall's tau.

    Parameters
    ----------
    x, y : list, array or Series, optional
        Paired losses of the two risks (the same period or event in each row). ``x`` may also be a
        DataFrame with exactly two columns. Used for Kendall's tau and, without ``marginals``, as
        the distribution of each risk.
    family : {"gaussian", "t", "clayton", "gumbel", "frank"}
        The copula. Clayton links small values more strongly, Gumbel large values; Gaussian and Frank
        are symmetric; t links both tails.
    marginals : pair, optional
        The distribution of each risk: two fit_losses results, or two pairs such as
        ``("gamma", {"shape": 2, "scale": 1000})``. Left out, the data themselves are used.
    tau : float, optional
        Kendall's tau to use instead of estimating it from x and y.
    df : float, default 4
        Degrees of freedom of the t copula (chosen, not fitted: Kendall's tau fixes only its correlation).
    levels : sequence of float
        Levels for VaR and TVaR of the total.
    n : int, default 100,000
        Number of simulated pairs.
    seed : int
        Random seed.

    Returns
    -------
    CalcResult
        The ``totals`` table compares independence, the fitted copula and perfect dependence
        (comonotonic); the ``copula`` table gives tau, theta and tail dependence.

    Notes
    -----
    Kendall's tau is tau-b (R's ``cor(method = "kendall")``). Parameters from tau (Nelsen): Gaussian and
    t rho = sin(pi tau / 2); Clayton theta = 2 tau / (1 - tau); Gumbel theta = 1 / (1 - tau); Frank
    solves tau = 1 + 4 (D1(theta) - 1) / theta with the Debye function D1. Simulation is exact:
    normal and t variables, Marshall-Olkin with gamma (Clayton) and positive stable (Gumbel)
    frailties, and conditional inversion (Frank).

    Examples
    --------
    >>> from plainmetrics.risk_theory import copula_sum
    >>> res = copula_sum(tau=0.5, family="clayton", marginals=(("exponential", {"scale": 1}),) * 2, n=10_000)
    >>> res.values["theta"]
    2.0
    """
    func = "copula_sum"
    if not isinstance(family, str) or family.strip().lower() not in FAMILIES:
        raise ValueError(f"{func}: family must be one of {', '.join(FAMILIES)}.")
    fam = family.strip().lower()
    lv = check_levels(levels, func)
    nsim = check_n(n, func)
    seed = check_seed(seed, func)
    df = _number(df, "df", func, inclusive=False)
    if df > 1000:
        raise ValueError(f"{func}: df must be a number between 0 and 1000.")
    if isinstance(x, pd.DataFrame):
        if y is not None or x.shape[1] != 2:
            raise ValueError(f"{func}: give a DataFrame with exactly two columns, or x and y separately.")
        x, y = x.iloc[:, 0], x.iloc[:, 1]
    xs = ys = None
    if x is not None or y is not None:
        if x is None or y is None:
            raise ValueError(f"{func}: give both x and y (paired losses).")
        xs, ys = as_numbers(x, func, "x"), as_numbers(y, func, "y")
        if xs.size != ys.size:
            raise ValueError(f"{func}: x and y must have the same length (one pair per row).")
        if xs.size < 10:
            raise ValueError(f"{func}: needs at least 10 pairs to estimate Kendall's tau; got {xs.size}.")
        if np.ptp(xs) == 0 or np.ptp(ys) == 0:
            raise ValueError(f"{func}: x and y must both vary; a constant column has no dependence.")
    if tau is None:
        if xs is None or ys is None:
            raise ValueError(f"{func}: give paired data x and y, or a Kendall's tau with tau=.")
        tau_val = float(stats.kendalltau(xs, ys).statistic)
        tau_source = M("estimated from {n} pairs", "diperkirakan dari {n} pasangan", n=xs.size)
    else:
        tau_val = _number(tau, "tau", func, low=-math.inf)
        if not -1 < tau_val < 1:
            raise ValueError(f"{func}: tau must be a number strictly between -1 and 1.")
        tau_source = M("given", "diberikan")
    if abs(tau_val) > 0.98:
        raise ValueError(f"{func}: Kendall's tau of {num(tau_val)} is too close to +-1 to simulate reliably.")
    if fam in ("clayton", "gumbel") and tau_val <= 0:
        raise ValueError(
            f"{func}: the {fam} copula only models positive dependence, but Kendall's tau is {num(tau_val)}. "
            "Use family='gaussian' or 'frank'."
        )
    if marginals is None:
        if xs is None or ys is None:
            raise ValueError(f"{func}: without data, give marginals=(margin of risk 1, margin of risk 2).")
        m1: Any = np.sort(xs)
        m2: Any = np.sort(ys)
        margin_text = M("the data themselves", "data itu sendiri")
        margin_note = M(
            " With the data themselves as the distributions, the total can never go above the largest x plus the "
            "largest y (so TVaR can be n/a); for the far tail, fit distributions with pm.fit_losses and pass them as "
            "marginals.",
            " Karena distribusinya adalah data itu sendiri, total tidak pernah melebihi x terbesar ditambah y "
            "terbesar (jadi TVaR bisa n/a); untuk ekor yang jauh, cocokkan distribusi dengan pm.fit_losses lalu berikan sebagai "
            "marginals.",
        )
    else:
        if not isinstance(marginals, (tuple, list)) or len(marginals) != 2:
            raise TypeError(f"{func}: marginals must be a pair: (margin of risk 1, margin of risk 2).")
        m1, m2 = _margin(marginals[0], func, "risk 1"), _margin(marginals[1], func, "risk 2")
        margin_text = M(
            "{a} and {b} distributions",
            "distribusi {a} dan {b}",
            a=DISTRIBUTIONS[m1[0]].label,
            b=DISTRIBUTIONS[m2[0]].label,
        )
        margin_note = M("", "")
    theta = theta_from_tau(fam, tau_val)
    rng = np.random.default_rng(seed)
    u_ind = rng.random((nsim, 2))  # drawn first, so they do not depend on the family
    u_com = rng.random(nsim)
    uv = simulate_copula(fam, theta, nsim, rng, float(df))
    totals = {
        "independent": _quantiles(u_ind[:, 0], m1) + _quantiles(u_ind[:, 1], m2),
        fam: _quantiles(uv[:, 0], m1) + _quantiles(uv[:, 1], m2),
        "comonotonic": _quantiles(u_com, m1) + _quantiles(u_com, m2),
    }
    rows = []
    for dep, s in totals.items():
        for a in lv:
            rows.append(
                {
                    "dependence": dep,
                    "level": a,
                    "mean": float(np.mean(s)),
                    "var": empirical_var(s, a),
                    "tvar": empirical_tvar(s, a),
                }
            )
    table = pd.DataFrame(rows)
    lower, upper = tail_dependence(fam, theta, float(df))
    cop = pd.DataFrame(
        {
            "family": [fam],
            "kendall_tau": [tau_val],
            "theta": [theta],
            "lower_tail": [lower],
            "upper_tail": [upper],
        }
    )
    top = lv[-1]

    def pick(dep: str, col: str) -> float:
        return float(table.loc[(table["dependence"] == dep) & (table["level"] == top), col].iloc[0])

    v_ind, v_cop, v_com = pick("independent", "var"), pick(fam, "var"), pick("comonotonic", "var")
    t_ind, t_cop = pick("independent", "tvar"), pick(fam, "tvar")
    extra = v_cop / v_ind - 1 if v_ind > 0 else math.nan
    values: dict[str, Any] = {
        "family": fam,
        "tau": tau_val,
        "theta": theta,
        "df": float(df) if fam == "t" else None,
        "lower_tail": lower,
        "upper_tail": upper,
        "levels": lv,
        "var_independent": v_ind,
        "var_copula": v_cop,
        "var_comonotonic": v_com,
        "tvar_independent": t_ind,
        "tvar_copula": t_cop,
        "uv_preview": uv[: min(nsim, 2000)],
        "n": nsim,
        "seed": seed,
    }
    names = {
        "gaussian": M("Gaussian", "Gaussian"),
        "t": M("t ({df} degrees of freedom)", "t ({df} derajat bebas)", df=num(float(df))),
        "clayton": M("Clayton", "Clayton"),
        "gumbel": M("Gumbel", "Gumbel"),
        "frank": M("Frank", "Frank"),
    }
    return calc(
        name=M("Sum of two dependent risks (copula)", "Jumlah dua risiko yang saling terkait (kopula)"),
        key="copula_sum",
        works_out=M(
            "How big the total of two risks can get when they tend to move together, using a {fam} copula (a "
            "recipe that ties the two risks together while keeping each one's own distribution). Kendall's tau "
            "is {tau} ({src}); each risk follows {m}.",
            "Seberapa besar total dua risiko bisa terjadi ketika keduanya cenderung bergerak bersama, memakai kopula "
            "{fam} (resep yang mengikat kedua risiko tanpa mengubah distribusi masing-masing). Tau Kendall {tau} "
            "({src}); setiap risiko mengikuti {m}.",
            fam=names[fam],
            tau=num(tau_val),
            src=tau_source,
            m=margin_text,
        ),
        answer=M(
            "At {lv}, the VaR of the total is {vc} with this dependence, against {vi} if the risks were independent "
            "({ch}) and {vm} if they always moved together. TVaR: {tc} against {ti}.",
            "Pada {lv}, VaR total adalah {vc} dengan keterkaitan ini, dibandingkan {vi} jika kedua risiko "
            "independen ({ch}) dan {vm} jika keduanya selalu bergerak bersama. TVaR: {tc} dibandingkan {ti}.",
            lv=pct(top),
            vc=money(v_cop),
            vi=money(v_ind),
            ch=M("{s}{c}", "{s}{c}", s="+" if extra >= 0 else "", c=pct(extra)),
            vm=money(v_com),
            tc=money(t_cop),
            ti=money(t_ind),
        ),
        meaning=M(
            "Kendall's tau runs from -1 to 1: 0 means no link, 1 means the two always rise and fall together. When "
            "risks move together, bad years for both come at the same time, so the total is riskier than "
            "independence suggests. Tail dependence (lower {lo}, upper {up}) is the chance that one risk is "
            "extreme when the other one is.{note}",
            "Tau Kendall berkisar dari -1 sampai 1: 0 berarti tidak terkait, 1 berarti keduanya selalu naik dan "
            "turun bersama. Ketika risiko bergerak bersama, tahun buruk keduanya datang bersamaan, jadi total lebih "
            "berisiko daripada anggapan independen. Ketergantungan ekor (bawah {lo}, atas {up}) adalah peluang satu "
            "risiko ekstrem ketika risiko lainnya juga ekstrem.{note}",
            lo=num(lower),
            up=num(upper),
            note=margin_note,
        ),
        next_step=M(
            "Try another family (Gumbel if big losses come together, Clayton if small ones do) to see how much the "
            "answer depends on it. result.plot() shows the simulated pairs; pm.risk_measures gives VaR and TVaR of a "
            "single risk.",
            "Coba keluarga lain (Gumbel jika kerugian besar datang bersamaan, Clayton jika kerugian kecil yang "
            "bersamaan) untuk melihat seberapa besar jawabannya bergantung pada pilihan itu. result.plot() "
            "menampilkan pasangan hasil simulasi; pm.risk_measures memberi VaR dan TVaR satu risiko.",
        ),
        figures=[
            Figure(M("Kendall's tau", "tau Kendall"), tau_val, num(tau_val)),
            Figure(M("theta", "theta"), theta, num(theta, 4)),
            Figure(M("VaR {lv} of the total", "VaR {lv} total", lv=pct(top)), v_cop, money(v_cop)),
        ],
        tables={"totals": table, "copula": cop},
        table_titles={
            "totals": M(
                "The total under independence, the fitted copula and perfect dependence",
                "Total jika independen, dengan kopula, dan jika bergerak persis bersama",
            ),
            "copula": M("The fitted copula", "Kopula hasil pencocokan"),
        },
        values=values,
        warning=bool(extra > 0.1) if math.isfinite(extra) else None,
        plotter=_copula_plot,
    )


# --------------------------------------------------------------------------------------------
# ruin_probability
# --------------------------------------------------------------------------------------------


def _amount(x: float) -> str:
    """Money, but a plain 0 for nothing."""
    return "0" if x == 0 else money(x)


def _mgf(dist: str, p: dict[str, float]) -> tuple[Any, float] | None:
    """The moment generating function of the claim size and the edge of where it exists, or None."""
    if dist == "exponential":
        th = p["scale"]
        return (lambda r: 1 / (1 - th * r)), 1 / th
    if dist == "gamma":
        a, th = p["shape"], p["scale"]
        return (lambda r: (1 - th * r) ** (-a)), 1 / th
    if dist == "weibull" and p["shape"] >= 1:
        if p["shape"] == 1:
            return _mgf("exponential", {"scale": p["scale"]})
        tau, sc = p["shape"], p["scale"]

        def m(r: float) -> float:
            # E[exp(rX)] = int_0^inf exp(r sc y - y^tau) d(y^tau) with y = x / sc; written in logs so
            # nothing overflows.
            def g(y: float) -> float:
                with np.errstate(over="ignore", under="ignore"):
                    return (
                        float(np.exp(r * sc * y - y**tau + math.log(tau) + (tau - 1) * math.log(y)))
                        if y > 0
                        else 0.0
                    )

            val, _ = integrate.quad(g, 0, math.inf, epsabs=0, epsrel=1e-12, limit=400)
            return float(val)

        return m, math.inf
    return None


def adjustment_coefficient(dist: str, p: dict[str, float], loading: float) -> float | None:
    """Smallest R > 0 with M_X(R) = 1 + (1 + loading) E[X] R (Cramer-Lundberg), or None if no MGF."""
    found = _mgf(dist, p)
    if found is None:
        return None
    mgf, edge = found
    mu = moment(dist, p, 1)

    def h(r: float) -> float:
        return float(mgf(r)) - 1 - (1 + loading) * mu * r

    if dist == "exponential" or (dist == "weibull" and p["shape"] == 1):
        return loading / ((1 + loading) * mu)
    lo = 1e-12 / mu
    if math.isfinite(edge):
        hi = edge * (1 - 1e-12)
    else:
        hi = 1 / mu
        while h(hi) <= 0:
            hi *= 2
    return float(optimize.brentq(h, lo, hi, xtol=1e-15, rtol=1e-14))


def _erlang_psi(shape: int, scale: float, lam: float, c: float, u: np.ndarray) -> np.ndarray:
    """Exact infinite-horizon ruin probability for Erlang claims (phase-type; Asmussen, as actuar::ruin)."""
    beta = 1 / scale
    T = -beta * np.eye(shape) + beta * np.eye(shape, k=1)
    pi = np.zeros(shape)
    pi[0] = 1.0
    t = -T @ np.ones(shape)
    pi_plus = (lam / c) * pi @ np.linalg.inv(-T)
    Q = T + np.outer(t, pi_plus)
    return np.array([float(pi_plus @ linalg.expm(Q * uu) @ np.ones(shape)) for uu in u])


def _ruin_plot(result: CalcResult, ax: Any = None, **kwargs: Any) -> Any:
    plt = need_matplotlib()
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))
    tab = result.tables["ruin"]
    u = tab["initial_surplus"].to_numpy(dtype=float)
    if tab["exact"].notna().any():
        ax.plot(u, tab["exact"], "o-", color="#2563eb", label="exact (no time limit)")
    if tab["lundberg_bound"].notna().any():
        ax.plot(u, tab["lundberg_bound"], "--", color="#b91c1c", label="Lundberg bound")
    if "simulated" in tab and tab["simulated"].notna().any():
        ax.errorbar(
            u, tab["simulated"], yerr=2 * tab["se"], fmt="s", color="#047857", label="simulated (time limit)"
        )
    ax.set_xlabel("initial surplus u")
    ax.set_ylabel("probability of ruin")
    ax.set_title(kwargs.get("title", "Chance the surplus ever falls below zero"))
    ax.legend()
    return ax


def ruin_probability(
    claims: Any = "exponential",
    params: Any = None,
    *,
    loading: float = 0.2,
    initial_surplus: Any = 0.0,
    rate: float = 1.0,
    horizon: float | None = None,
    n: int = 10_000,
    seed: int = DEFAULT_SEED,
) -> CalcResult:
    """The probability of ruin in the Cramer-Lundberg model.

    Claims arrive at random (a Poisson process with ``rate`` claims per unit of time), and premiums
    come in steadily at c = (1 + loading) x rate x mean claim. Ruin means the surplus
    u + c t - (claims so far) ever drops below zero.

    Parameters
    ----------
    claims : str or fit_losses result
        The claim size distribution, for example "exponential" or "gamma".
    params : dict or fit_losses result, optional
        Its parameters, for example ``{"scale": 1000}``.
    loading : float, default 0.2
        The safety loading theta: premiums are (1 + theta) times the expected claims. Must be > 0.
    initial_surplus : float or list, default 0
        The starting money u (one value or several).
    rate : float, default 1
        Expected number of claims per unit of time (only matters with a ``horizon``).
    horizon : float, optional
        Give a time limit to also simulate the chance of ruin before that time.
    n : int, default 10,000
        Number of simulated paths (with a horizon).
    seed : int
        Random seed.

    Returns
    -------
    CalcResult
        ``values["adjustment_coefficient"]`` (R, or None for heavy-tailed claims), and per surplus the
        Lundberg bound exp(-R u), the exact probability (exponential and whole-number-shape gamma
        claims) and the simulated finite-horizon probability with its standard error.

    Notes
    -----
    R solves M_X(R) = 1 + (1 + theta) E[X] R (``actuar::adjCoef``). Exponential claims:
    psi(u) = exp(-theta u / ((1 + theta) mu)) / (1 + theta); Erlang claims use the phase-type formula of
    Asmussen (as ``actuar::ruin``). Heavy-tailed claims (lognormal, Pareto, log-logistic, Weibull with
    shape < 1) have no R, so there is no Lundberg bound; use the simulation.

    Examples
    --------
    >>> from plainmetrics.risk_theory import ruin_probability
    >>> round(float(ruin_probability("exponential", {"scale": 1.0}, loading=0.25).values["exact"][0]), 4)
    0.8
    """
    func = "ruin_probability"
    name, p = resolve(claims, params, func)
    theta = _number(loading, "loading", func, low=-math.inf)
    if not 0 < theta <= 100:
        raise ValueError(
            f"{func}: loading must be greater than 0 (for example 0.2 for premiums 20% above expected claims); "
            "with 0 or less, ruin is certain."
        )
    lam = _number(rate, "rate", func, inclusive=False)
    if lam > 1e6:
        raise ValueError(f"{func}: rate must be a number of claims per unit of time, at most 1,000,000.")
    us = np.atleast_1d(as_numbers(np.atleast_1d(initial_surplus), func, "initial surplus values"))
    if us.size > 200 or np.any(us < 0):
        raise ValueError(f"{func}: give 1 to 200 initial surplus values, each 0 or more.")
    mu = moment(name, p, 1)
    if not math.isfinite(mu):
        raise ValueError(
            f"{func}: the claim size has no finite mean, so premiums cannot be set; check the parameters."
        )
    c = (1 + theta) * lam * mu
    R = adjustment_coefficient(name, p, theta)
    bound = np.exp(-R * us) if R is not None else np.full(us.size, np.nan)
    exact = np.full(us.size, np.nan)
    if name == "exponential":
        exact = np.exp(-theta * us / ((1 + theta) * mu)) / (1 + theta)
    elif name == "gamma" and abs(p["shape"] - round(p["shape"])) < 1e-12 and 1 <= round(p["shape"]) <= 50:
        exact = _erlang_psi(int(round(p["shape"])), p["scale"], lam, c, us)
    table = pd.DataFrame({"initial_surplus": us, "lundberg_bound": bound, "exact": exact})
    values: dict[str, Any] = {
        "claims": name,
        "params": p,
        "loading": theta,
        "rate": lam,
        "premium_rate": c,
        "adjustment_coefficient": R,
        "initial_surplus": us,
        "lundberg_bound": bound,
        "exact": exact,
    }
    sim_msg = M("", "")
    if horizon is not None:
        horizon = _number(horizon, "horizon (a length of time)", func, inclusive=False)
        nsim = check_n(n, func, low=100)
        seed = check_seed(seed, func)
        if nsim * lam * float(horizon) > MAX_DRAWS:
            raise ValueError(
                f"{func}: {nsim:,} paths x {num(lam * float(horizon))} expected claims each is more than "
                f"{MAX_DRAWS:,} draws. Use a smaller n or horizon."
            )
        rng = np.random.default_rng(seed)
        counts = rng.poisson(lam * float(horizon), nsim)
        total = int(counts.sum())
        if total > MAX_DRAWS:  # pragma: no cover - guarded by the expected-count check above
            raise ValueError(f"{func}: the simulation needs too many draws; use a smaller n or horizon.")
        lowest = np.full(nsim, math.inf)  # lowest of (premiums - claims) just after a claim, per path
        if total:
            path = np.repeat(np.arange(nsim), counts)
            times = rng.uniform(0, float(horizon), total)
            times = times[np.lexsort((times, path))]
            amounts = np.asarray(frozen(name, p).rvs(size=total, random_state=rng), dtype=float)
            cum = np.cumsum(amounts)
            has = counts > 0
            starts = (np.cumsum(counts) - counts)[has]
            before = np.where(starts > 0, cum[np.maximum(starts - 1, 0)], 0.0)
            gap = c * times - (cum - np.repeat(before, counts[has]))
            lowest[has] = np.minimum.reduceat(gap, starts)
        sim = np.array([float(np.mean(lowest < -uu)) for uu in us])
        se = np.sqrt(sim * (1 - sim) / nsim)
        table["simulated"] = sim
        table["se"] = se
        values.update(simulated=sim, se=se, horizon=float(horizon), n=nsim, seed=seed)
        sim_msg = M(
            " Within {h} units of time ({k} claims expected), {n} simulated paths give a {p} chance of ruin from "
            "u = {u}.",
            " Dalam {h} satuan waktu ({k} klaim diharapkan), {n} jalur simulasi memberi peluang bangkrut {p} dari "
            "u = {u}.",
            h=num(float(horizon)),
            k=num(lam * float(horizon)),
            n=f"{nsim:,}",
            p=pct(float(sim[0])),
            u=_amount(float(us[0])),
        )
    u0 = float(us[0])
    if not np.isnan(exact[0]):
        answer = M(
            "Starting with {u}, the chance of ever being ruined is {p}.{sim}",
            "Dengan modal awal {u}, peluang pernah bangkrut adalah {p}.{sim}",
            u=_amount(u0),
            p=pct(float(exact[0]), 2),
            sim=sim_msg,
        )
    elif R is not None:
        answer = M(
            "Starting with {u}, the chance of ever being ruined is at most {b} (Lundberg bound).{sim}",
            "Dengan modal awal {u}, peluang pernah bangkrut paling besar {b} (batas Lundberg).{sim}",
            u=_amount(u0),
            b=pct(float(bound[0]), 2),
            sim=sim_msg,
        )
    else:
        answer = M(
            "Large claims are too likely for the Lundberg bound (no adjustment coefficient exists).{sim}",
            "Klaim besar terlalu mungkin terjadi untuk batas Lundberg (koefisien penyesuaian tidak ada).{sim}",
            sim=sim_msg,
        )
    r_msg = (
        M(
            "The adjustment coefficient R = {r} measures how fast the danger shrinks as the starting money grows: "
            "the chance of ruin is at most exp(-R u) (the Lundberg bound).",
            "Koefisien penyesuaian R = {r} mengukur seberapa cepat bahaya mengecil ketika modal awal bertambah: "
            "peluang bangkrut paling besar exp(-R u) (batas Lundberg).",
            r=num(R, 6),
        )
        if R is not None
        else M(
            "With heavy-tailed claims (rare, huge claims) the chance of ruin shrinks slowly as the starting money "
            "grows, and no exponential bound holds.",
            "Dengan klaim berekor berat (klaim langka yang sangat besar) peluang bangkrut mengecil perlahan ketika "
            "modal awal bertambah, dan tidak ada batas eksponensial yang berlaku.",
        )
    )
    return calc(
        name=M("Probability of ruin (Cramer-Lundberg)", "Peluang kebangkrutan (Cramer-Lundberg)"),
        key="ruin_probability",
        works_out=M(
            "The chance that the insurer's money (surplus) ever falls below zero, when claims arrive at random and "
            "premiums come in at {c} per unit of time, {th} more than the expected claims.",
            "Peluang dana perusahaan asuransi (surplus) pernah turun di bawah nol, ketika klaim datang secara acak "
            "dan premi masuk {c} per satuan waktu, {th} lebih besar dari klaim harapan.",
            c=money(c),
            th=pct(theta),
        ),
        answer=answer,
        meaning=M(
            "Ruin means running out of money at some moment, even if things would get better later. {r}",
            "Bangkrut berarti kehabisan dana pada suatu saat, walaupun keadaan mungkin membaik sesudahnya. {r}",
            r=r_msg,
        ),
        next_step=M(
            "Raise the starting surplus or the loading and compare; give horizon= to simulate a fixed number of "
            "years. To size capital for one year, use pm.aggregate_loss and pm.risk_measures.",
            "Naikkan surplus awal atau loading lalu bandingkan; isi horizon= untuk menyimulasikan jumlah tahun "
            "tertentu. Untuk menentukan modal satu tahun, gunakan pm.aggregate_loss dan pm.risk_measures.",
        ),
        figures=[
            Figure(
                M("adjustment coefficient R", "koefisien penyesuaian R"),
                R,
                num(R, 6) if R is not None else "n/a",
            ),
            Figure(M("premium rate", "laju premi"), c, money(c)),
        ],
        tables={"ruin": table},
        table_titles={
            "ruin": M(
                "Chance of ruin for each starting surplus", "Peluang bangkrut untuk setiap surplus awal"
            )
        },
        values=values,
        warning=bool(np.nanmax(np.concatenate([exact, values.get("simulated", np.array([np.nan]))])) > 0.05)
        if (np.isfinite(exact).any() or "simulated" in values)
        else None,
        plotter=_ruin_plot,
    )
