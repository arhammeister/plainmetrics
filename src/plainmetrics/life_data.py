"""Reliability and life data: Weibull, exponential, lognormal, systems and availability (added in 0.5.0).

Life data are times to failure (hours, cycles, kilometres). Some units may
still be working when the test stops: their times are *censored* (we only know
they lasted at least that long). These tools use the censored units too.

- :func:`weibull` - 2- or 3-parameter Weibull by maximum likelihood or median-rank
  regression, with B10 life, MTTF, reliability and hazard. The MLE matches R's
  ``survival::survreg(dist = "weibull")``.
- :func:`exponential_life` - constant failure rate, MTBF with chi-square limits.
- :func:`lognormal_life` - lognormal life, matching ``survreg(dist = "lognormal")``.
- :func:`system_reliability` - series, parallel and k-out-of-n systems.
- :func:`availability` - inherent availability from MTBF and MTTR.
- :func:`crow_amsaa` - reliability growth (Crow-AMSAA / NHPP power law).

References: Meeker & Escobar, *Statistical Methods for Reliability Data*
(1998); Abernethy, *The New Weibull Handbook* (5th ed., 2006); Ebeling, *An
Introduction to Reliability and Maintainability Engineering* (2nd ed., 2010);
MIL-HDBK-189C (2011) for Crow-AMSAA.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

from ._advice_core import Msg
from ._bilingual import add_labels
from ._msgresult import M
from ._ops_core import (
    OpsReport,
    Section,
    check_choice,
    fmt,
    numbers,
    ops_check,
    ops_report,
    positive,
    probability,
)
from ._result import Result

__all__ = [
    "weibull",
    "exponential_life",
    "lognormal_life",
    "system_reliability",
    "availability",
    "crow_amsaa",
    "b_life",
]

add_labels({"shape (beta)": "bentuk (beta)", "growth slope (beta)": "kemiringan pertumbuhan (beta)"})


def _life(times: Any, failed: Any) -> tuple[np.ndarray, np.ndarray]:
    t = numbers(times, "times", min_size=2, strictly_positive=True)
    if failed is None:
        f = np.ones(t.size, dtype=bool)
    else:
        fr = np.asarray(failed)
        if fr.shape != t.shape:
            raise ValueError(f"failed must have one entry per time ({t.size}); got {fr.size}.")
        vals = {int(v) for v in np.unique(fr).tolist()} if fr.dtype != object else {-1}
        if not vals <= {0, 1}:
            raise ValueError(
                "failed must be 1/True (the unit failed) or 0/False (still working when the test stopped)."
            )
        f = fr.astype(bool)
    if f.sum() < 2:
        raise ValueError("At least 2 failures are needed to fit a life distribution.")
    return t, f


def _hessian(fun: Any, x: np.ndarray, h: float = 1e-4) -> np.ndarray:
    """Central-difference Hessian of a scalar function."""
    k = x.size
    out = np.zeros((k, k))
    for i in range(k):
        for j in range(i, k):
            ei = np.zeros(k)
            ej = np.zeros(k)
            ei[i] = h
            ej[j] = h
            v = (fun(x + ei + ej) - fun(x + ei - ej) - fun(x - ei + ej) + fun(x - ei - ej)) / (4 * h * h)
            out[i, j] = out[j, i] = v
    return out


def _wb_negll(theta: np.ndarray, t: np.ndarray, f: np.ndarray) -> float:
    """Negative Weibull log-likelihood in (log eta, log beta)."""
    eta, beta = np.exp(theta[0]), np.exp(theta[1])
    z = (t / eta) ** beta
    ll = np.sum(f * (np.log(beta) - beta * np.log(eta) + (beta - 1) * np.log(t))) - np.sum(z)
    return float(-ll)


def _median_ranks(t: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Failure times and Bernard median ranks, with Johnson's adjusted ranks for censored data."""
    order = np.lexsort((~f, t))
    ts, fs = t[order], f[order]
    n = ts.size
    prev = 0.0
    times, ranks = [], []
    for i in range(n):
        if fs[i]:
            reverse = n - i
            prev = prev + (n + 1 - prev) / (1 + reverse)
            times.append(ts[i])
            ranks.append((prev - 0.3) / (n + 0.4))
    return np.array(times), np.array(ranks)


def _rank_fit(t: np.ndarray, f: np.ndarray, gamma: float = 0.0) -> tuple[float, float, float]:
    """Median-rank regression of x = ln(t - gamma) on y = ln(-ln(1 - F)) (rank regression on X)."""
    tt, F = _median_ranks(t, f)
    x = np.log(tt - gamma)
    y = np.log(-np.log(1 - F))
    lr = stats.linregress(y, x)  # x = a + b y -> beta = 1 / b, eta = exp(a)
    return float(np.exp(lr.intercept)), float(1 / lr.slope), float(lr.rvalue**2)


def _wb_mle(t: np.ndarray, f: np.ndarray) -> tuple[float, float, np.ndarray, float]:
    eta0, beta0, _ = _rank_fit(t, f)
    start = np.log([max(eta0, 1e-12), max(beta0, 1e-3)])
    res = optimize.minimize(_wb_negll, start, args=(t, f), method="BFGS", options={"gtol": 1e-10})
    res = optimize.minimize(
        _wb_negll,
        res.x,
        args=(t, f),
        method="Nelder-Mead",
        options={"xatol": 1e-12, "fatol": 1e-14, "maxiter": 20000},
    )
    theta = res.x
    cov = np.linalg.inv(_hessian(lambda v: _wb_negll(v, t, f), theta))
    return float(np.exp(theta[0])), float(np.exp(theta[1])), cov, float(-res.fun)


def b_life(eta: float, beta: float, p: float = 0.10, gamma: float = 0.0) -> float:
    """The time by which a share ``p`` of units has failed (B10 life for p = 0.10)."""
    return float(
        gamma + positive(eta, "eta") * (-np.log1p(-probability(p, "p"))) ** (1 / positive(beta, "beta"))
    )


def _beta_reading(beta: float) -> Msg:
    if beta < 0.95:
        return M(
            "beta = {b} is below 1: the failure rate falls with age. These are early ('infant mortality') failures: "
            "look at manufacturing, assembly or burn-in, not at wear.",
            "beta = {b} di bawah 1: laju kegagalan turun seiring umur. Ini kegagalan dini ('infant mortality'): "
            "periksa proses produksi, perakitan atau burn-in, bukan keausan.",
            b=fmt(beta, 2),
        )
    if beta <= 1.05:
        return M(
            "beta = {b} is about 1: failures happen at random, at a constant rate. Preventive replacement does not help.",
            "beta = {b} sekitar 1: kegagalan terjadi acak dengan laju tetap. Penggantian preventif tidak membantu.",
            b=fmt(beta, 2),
        )
    return M(
        "beta = {b} is above 1: the failure rate rises with age (wear-out). Planned replacement before the B10 life can pay off.",
        "beta = {b} di atas 1: laju kegagalan naik seiring umur (aus). Penggantian terjadwal sebelum umur B10 bisa menguntungkan.",
        b=fmt(beta, 2),
    )


def weibull(
    times: Any,
    failed: Any = None,
    method: str = "mle",
    three_parameter: bool = False,
    at: float | Sequence[float] | None = None,
    confidence: float = 0.95,
) -> OpsReport:
    """Fit a Weibull life distribution in one call.

    Parameters
    ----------
    times : list or array
        Time (or cycles, km) to failure, or to the end of the test for units
        still working.
    failed : list of 0/1 or bool, optional
        1 if the unit failed, 0 if it was still working (censored). By default
        every unit failed.
    method : {"mle", "rank"}, default "mle"
        Maximum likelihood (best with censoring or 20+ failures) or median-rank
        regression (the classic Weibull paper method, often better with very
        few failures; Abernethy, 2006).
    three_parameter : bool, default False
        Also estimate a failure-free time (location gamma): no unit fails
        before gamma.
    at : float or list, optional
        Times at which to report reliability R(t) and the hazard rate.
    confidence : float, default 0.95

    Returns
    -------
    OpsReport
        ``values`` has "beta" (shape), "eta" (scale, the 63.2% life), "gamma",
        "b10", "b1", "mttf", "median_life", confidence intervals for beta and
        eta (MLE), and "loglik". ``tables["reliability"]`` has R(t) at ``at``.

    Notes
    -----
    The MLE (gamma = 0) is the same as R's
    ``survreg(Surv(t, failed) ~ 1, dist = "weibull")`` with
    beta = 1 / scale and eta = exp(intercept); intervals are Wald intervals
    on the log scale (Meeker & Escobar, 1998, sec. 8.4). Median ranks use
    Bernard's approximation and Johnson's adjustment for censored units.
    """
    t, f = _life(times, failed)
    how = check_choice(method, "method", ("mle", "rank"))
    conf = probability(confidence, "confidence")
    z = float(stats.norm.isf((1 - conf) / 2))
    gamma = 0.0
    cov = None
    loglik = None
    r2 = None
    if three_parameter:
        tmin = float(t.min())
        if how == "mle":

            def prof(g: float) -> float:
                return -_wb_mle(t - g, f)[3]
        else:

            def prof(g: float) -> float:
                return -_rank_fit(t, f, g)[2]

        opt = optimize.minimize_scalar(
            prof, bounds=(0.0, tmin * (1 - 1e-6)), method="bounded", options={"xatol": tmin * 1e-9}
        )
        gamma = float(opt.x) if prof(float(opt.x)) < prof(0.0) else 0.0
    if how == "mle":
        eta, beta, cov, loglik = _wb_mle(t - gamma, f)
    else:
        eta, beta, r2 = _rank_fit(t, f, gamma)
        loglik = -_wb_negll(np.log([eta, beta]), t - gamma, f)
    ci: dict[str, tuple[float, float]] = {}
    if cov is not None:
        se_le, se_lb = float(np.sqrt(cov[0, 0])), float(np.sqrt(cov[1, 1]))
        ci = {
            "eta": (eta * np.exp(-z * se_le), eta * np.exp(z * se_le)),
            "beta": (beta * np.exp(-z * se_lb), beta * np.exp(z * se_lb)),
        }
    b10 = b_life(eta, beta, 0.10, gamma)
    b1 = b_life(eta, beta, 0.01, gamma)
    mttf = float(gamma + eta * special.gamma(1 + 1 / beta))
    med = b_life(eta, beta, 0.5, gamma)
    at_list = [] if at is None else ([float(at)] if np.isscalar(at) else [float(v) for v in at])
    rel_rows = []
    for v in at_list:
        if v < 0:
            raise ValueError("Times in at=... cannot be negative.")
        tt = max(v - gamma, 0.0)
        rel = float(np.exp(-((tt / eta) ** beta)))
        hz = (
            float(beta / eta * (tt / eta) ** (beta - 1))
            if tt > 0
            else (0.0 if beta > 1 else float("inf") if beta < 1 else 1 / eta)
        )
        rel_rows.append({"time": v, "reliability": rel, "unreliability": 1 - rel, "hazard_rate": hz})
    rel_tab = pd.DataFrame(rel_rows, columns=["time", "reliability", "unreliability", "hazard_rate"])
    params = pd.DataFrame(
        {
            "parameter": ["beta (shape)", "eta (scale)", "gamma (location)"],
            "estimate": [beta, eta, gamma],
            "ci_low": [ci.get("beta", (np.nan,))[0], ci.get("eta", (np.nan,))[0], np.nan],
            "ci_high": [ci.get("beta", (np.nan, np.nan))[1], ci.get("eta", (np.nan, np.nan))[1], np.nan],
        }
    )
    lives = pd.DataFrame({"life": ["B1", "B10", "median (B50)", "MTTF"], "time": [b1, b10, med, mttf]})
    n_c = int((~f).sum())
    lines = [
        M(
            "{n} units, {nf} failures and {nc} still working (censored); fitted by {how}.",
            "{n} unit, {nf} gagal dan {nc} masih berfungsi (tersensor); diestimasi dengan {how}.",
            n=t.size,
            nf=int(f.sum()),
            nc=n_c,
            how=M("maximum likelihood", "maksimum likelihood")
            if how == "mle"
            else M("median-rank regression", "regresi median rank"),
        ),
        M(
            "Shape beta = {b}, scale eta = {e} (63.2% of units fail by then){g}.",
            "Bentuk beta = {b}, skala eta = {e} (63,2% unit gagal sebelum waktu itu){g}.",
            b=fmt(beta, 3),
            e=fmt(eta, 3),
            g=M(", failure-free time gamma = {g}", ", waktu bebas gagal gamma = {g}", g=fmt(gamma, 3))
            if gamma > 0
            else "",
        ),
        _beta_reading(beta),
        M(
            "B10 life {b10}: 10% of units fail by then. Mean time to failure {mttf}.",
            "Umur B10 {b10}: 10% unit gagal sebelum waktu itu. Rata-rata waktu menuju kegagalan (MTTF) {mttf}.",
            b10=fmt(b10, 2),
            mttf=fmt(mttf, 2),
        ),
    ]
    if ci:
        lines.append(
            M(
                "{c}% confidence interval for beta: {l} to {u}.",
                "Selang kepercayaan {c}% untuk beta: {l} sampai {u}.",
                c=fmt(100 * conf, 0),
                l=fmt(ci["beta"][0], 3),
                u=fmt(ci["beta"][1], 3),
            )
        )
    if int(f.sum()) < 5:
        lines.append(
            M(
                "Only {k} failures: the estimates are rough. The rank method is usually safer with so few failures.",
                "Hanya {k} kegagalan: estimasi masih kasar. Metode rank biasanya lebih aman dengan kegagalan sesedikit ini.",
                k=int(f.sum()),
            )
        )
    sections = [
        Section(
            ("Weibull fit", "Hasil Weibull"),
            list(lines),
            table=params,
            table_id_columns={"parameter": "parameter", "estimate": "estimasi"},
            digits=4,
        ),
        Section(
            ("Life", "Umur"), [], table=lives, table_id_columns={"life": "umur", "time": "waktu"}, digits=3
        ),
    ]
    if len(rel_tab):
        sections.append(
            Section(
                ("Reliability at chosen times", "Keandalan pada waktu terpilih"),
                [],
                table=rel_tab,
                table_id_columns={
                    "time": "waktu",
                    "reliability": "keandalan",
                    "unreliability": "peluang_gagal",
                    "hazard_rate": "laju_kegagalan",
                },
                digits=4,
            )
        )
    results: list[Result] = []
    if how == "mle" and beta > 0:
        results.append(_wear_check(beta, ci.get("beta")))

    def plot(ax: Any, language: str) -> None:
        tt, F = _median_ranks(t, f)
        ax.plot(np.log(tt - gamma), np.log(-np.log(1 - F)), "o", color="#1f4e79")
        grid = np.linspace(np.log(max((tt - gamma).min(), 1e-9)), np.log((tt - gamma).max()), 50)
        ax.plot(grid, beta * (grid - np.log(eta)), color="#b45309")
        ax.set_xlabel("ln(waktu)" if language == "id" else "ln(time)")
        ax.set_ylabel("ln(-ln(1 - F))")
        ax.set_title("Plot probabilitas Weibull" if language == "id" else "Weibull probability plot")

    return ops_report(
        method=("Weibull life analysis", "Analisis umur Weibull"),
        about=(
            "Describes how long units last and whether failures come early, at random or from wear-out.",
            "Menggambarkan berapa lama unit bertahan dan apakah kegagalan datang dini, acak atau karena aus.",
        ),
        sections=sections,
        values={
            "beta": beta,
            "eta": eta,
            "gamma": gamma,
            "b10": b10,
            "b1": b1,
            "mttf": mttf,
            "median_life": med,
            "ci": ci,
            "cov_log": None if cov is None else cov.tolist(),
            "loglik": loglik,
            "r_squared": r2,
            "failures": int(f.sum()),
            "censored": n_c,
        },
        tables={"parameters": params, "lives": lives, "reliability": rel_tab},
        results=results,
        plotter=plot,
    )


def _wear_check(beta: float, ci: tuple[float, float] | None) -> Result:
    lo, hi = ci if ci else (beta, beta)
    if lo > 1:
        outcome, problem = "wear_out", False
        verdict = M(
            "Wear-out: the failure rate rises with age (beta > 1).",
            "Aus: laju kegagalan naik seiring umur (beta > 1).",
        )
        step = M(
            "Plan preventive replacement or inspection before the B10 life.",
            "Rencanakan penggantian atau inspeksi preventif sebelum umur B10.",
        )
    elif hi < 1:
        outcome, problem = "infant_mortality", True
        verdict = M(
            "Early failures: the failure rate falls with age (beta < 1).",
            "Kegagalan dini: laju kegagalan turun seiring umur (beta < 1).",
        )
        step = M(
            "Look for manufacturing or assembly defects; burn-in or better quality checks remove weak units.",
            "Cari cacat produksi atau perakitan; burn-in atau pemeriksaan mutu yang lebih baik menyaring unit lemah.",
        )
    else:
        outcome, problem = "random", False
        verdict = M(
            "Random failures: the data fit a constant failure rate (beta close to 1).",
            "Kegagalan acak: data cocok dengan laju kegagalan tetap (beta mendekati 1).",
        )
        step = M(
            "Preventive replacement will not help; keep spares and use pm.exponential_life() for the MTBF.",
            "Penggantian preventif tidak membantu; siapkan suku cadang dan pakai pm.exponential_life() untuk MTBF.",
        )
    return ops_check(
        key="weibull_shape",
        name=M("What kind of failures are these?", "Jenis kegagalan apa ini?"),
        checks=M(
            "Whether the confidence interval of the Weibull shape beta lies above 1, below 1 or around 1.",
            "Apakah selang kepercayaan bentuk Weibull beta berada di atas 1, di bawah 1 atau di sekitar 1.",
        ),
        verdict=verdict,
        meaning=M(
            "The shape tells which maintenance strategy fits these parts.",
            "Bentuk ini menunjukkan strategi perawatan yang cocok untuk part ini.",
        ),
        next_step=step,
        statistic=beta,
        problem=problem,
        statistic_name="shape (beta)",
        outcome=outcome,
        mark_text="" if problem else "[->]",
    )


def exponential_life(
    times: Any, failed: Any = None, confidence: float = 0.95, at: float | None = None
) -> OpsReport:
    """Constant failure rate: failure rate, MTBF with chi-square limits, reliability.

    Parameters
    ----------
    times, failed : as in :func:`weibull`
        Every unit's operating time and whether it failed (1) or was still
        working at the end (0).
    confidence : float, default 0.95
    at : float, optional
        Mission time for R(t) = exp(-t / MTBF).

    Notes
    -----
    lambda = r / T (failures over total time); MTBF = T / r. The two-sided
    limits are 2T / chi2(1 - a/2, 2r + 2) and 2T / chi2(a/2, 2r), the
    time-terminated test (Ebeling, 2010, sec. 15.2). The point estimate equals
    ``survreg(dist = "exponential")``.
    """
    t, f = _life(times, failed)
    conf = probability(confidence, "confidence")
    a = 1 - conf
    total = float(t.sum())
    r = int(f.sum())
    mtbf = total / r
    lam = r / total
    lo = 2 * total / float(stats.chi2.ppf(1 - a / 2, 2 * r + 2))
    hi = 2 * total / float(stats.chi2.ppf(a / 2, 2 * r))
    lines = [
        M(
            "{r} failures in a total of {T} hours (or cycles): failure rate {lam} per hour, MTBF {m}.",
            "{r} kegagalan dalam total {T} jam (atau siklus): laju kegagalan {lam} per jam, MTBF {m}.",
            r=r,
            T=fmt(total, 2),
            lam=fmt(lam, 6),
            m=fmt(mtbf, 2),
        ),
        M(
            "{c}% confidence interval for the MTBF: {l} to {u}.",
            "Selang kepercayaan {c}% untuk MTBF: {l} sampai {u}.",
            c=fmt(100 * conf, 0),
            l=fmt(lo, 2),
            u=fmt(hi, 2),
        ),
    ]
    rel = None
    if at is not None:
        tt = positive(at, "at", allow_zero=True)
        rel = float(np.exp(-tt / mtbf))
        lines.append(
            M(
                "Chance a unit runs {t} without failing: {r}%.",
                "Peluang unit bekerja {t} tanpa gagal: {r}%.",
                t=fmt(tt, 2),
                r=fmt(100 * rel, 2),
            )
        )
    lines.append(
        M(
            "This assumes failures come at a constant rate. Check it with pm.weibull(...): beta should be near 1.",
            "Ini mengasumsikan laju kegagalan tetap. Periksa dengan pm.weibull(...): beta harus mendekati 1.",
        )
    )
    return ops_report(
        method=("Exponential life (constant failure rate)", "Umur eksponensial (laju kegagalan tetap)"),
        about=(
            "Estimates the failure rate and the mean time between failures when failures come at random.",
            "Mengestimasi laju kegagalan dan rata-rata waktu antarkegagalan bila kegagalan terjadi acak.",
        ),
        sections=[Section(("Failure rate and MTBF", "Laju kegagalan dan MTBF"), list(lines))],
        values={
            "failure_rate": lam,
            "mtbf": mtbf,
            "mtbf_ci": (lo, hi),
            "total_time": total,
            "failures": r,
            "reliability": rel,
        },
    )


def lognormal_life(
    times: Any, failed: Any = None, at: float | Sequence[float] | None = None, confidence: float = 0.95
) -> OpsReport:
    """Fit a lognormal life distribution by maximum likelihood (with censoring).

    Lognormal life suits fatigue cracks, corrosion and repair times. The
    estimates match R's ``survreg(Surv(t, failed) ~ 1, dist = "lognormal")``:
    ``mu`` is the mean of log time and ``sigma`` its standard deviation.
    """
    t, f = _life(times, failed)
    conf = probability(confidence, "confidence")
    y = np.log(t)

    def negll(th: np.ndarray) -> float:
        mu, s = th[0], np.exp(th[1])
        zz = (y - mu) / s
        return float(
            -(np.sum(f * (stats.norm.logpdf(zz) - np.log(s) - y)) + np.sum(~f * stats.norm.logsf(zz)))
        )

    start = np.array([y[f].mean(), np.log(max(y[f].std(ddof=1), 1e-3))])
    res = optimize.minimize(negll, start, method="BFGS", options={"gtol": 1e-10})
    res = optimize.minimize(
        negll, res.x, method="Nelder-Mead", options={"xatol": 1e-12, "fatol": 1e-14, "maxiter": 20000}
    )
    mu, sigma = float(res.x[0]), float(np.exp(res.x[1]))
    cov = np.linalg.inv(_hessian(negll, res.x))
    z = float(stats.norm.isf((1 - conf) / 2))
    med = float(np.exp(mu))
    mean = float(np.exp(mu + sigma**2 / 2))
    b10 = float(np.exp(mu + sigma * stats.norm.ppf(0.10)))
    at_list = [] if at is None else ([float(at)] if np.isscalar(at) else [float(v) for v in at])
    rel_tab = pd.DataFrame(
        [
            {"time": v, "reliability": float(stats.norm.sf((np.log(v) - mu) / sigma))}
            for v in at_list
            if v > 0
        ],
        columns=["time", "reliability"],
    )
    se_mu = float(np.sqrt(cov[0, 0]))
    lines = [
        M(
            "Median life {m} (95% CI {l} to {u}); mean life {mean}; B10 life {b10}.",
            "Umur median {m} (SK 95% {l} sampai {u}); umur rata-rata {mean}; umur B10 {b10}.",
            m=fmt(med, 2),
            l=fmt(float(np.exp(mu - z * se_mu)), 2),
            u=fmt(float(np.exp(mu + z * se_mu)), 2),
            mean=fmt(mean, 2),
            b10=fmt(b10, 2),
        ),
        M(
            "Log-scale parameters: mu = {mu}, sigma = {s}.",
            "Parameter skala log: mu = {mu}, sigma = {s}.",
            mu=fmt(mu, 4),
            s=fmt(sigma, 4),
        ),
    ]
    return ops_report(
        method=("Lognormal life analysis", "Analisis umur lognormal"),
        about=(
            "Describes life when failures come from slow growth such as fatigue cracks or corrosion.",
            "Menggambarkan umur bila kegagalan berasal dari pertumbuhan lambat seperti retak lelah atau korosi.",
        ),
        sections=[
            Section(
                ("Lognormal fit", "Hasil lognormal"),
                list(lines),
                table=rel_tab if len(rel_tab) else None,
                digits=4,
            )
        ],
        values={
            "mu": mu,
            "sigma": sigma,
            "median_life": med,
            "mean_life": mean,
            "b10": b10,
            "loglik": float(-res.fun),
            "cov": cov.tolist(),
        },
        tables={"reliability": rel_tab},
    )


# ---------------------------------------------------------------------------------------------
# Systems
# ---------------------------------------------------------------------------------------------


def _system_value(spec: Any, depth: int = 0) -> float:
    if depth > 50:
        raise ValueError("The system description is nested too deeply.")
    if isinstance(spec, (int, float, np.floating, np.integer)) and not isinstance(spec, bool):
        return probability(spec, "component reliability", open_interval=False)
    if isinstance(spec, dict) and len(spec) == 1:
        kind, parts = next(iter(spec.items()))
        kind = check_choice(str(kind), "system part", ("series", "parallel", "k_of_n"))
        if kind == "k_of_n":
            if not (isinstance(parts, (tuple, list)) and len(parts) == 2):
                raise ValueError("Write a k-out-of-n block as {'k_of_n': (k, [r1, r2, ...])}.")
            k, comps = parts
            rs = [_system_value(c, depth + 1) for c in comps]
            if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 1 <= int(k) <= len(rs):
                raise ValueError(f"k must be a whole number from 1 to {len(rs)}.")
            return _k_of_n(int(k), rs)
        if not isinstance(parts, (list, tuple)) or len(parts) == 0:
            raise ValueError(f"Write a {kind} block as {{'{kind}': [part1, part2, ...]}}.")
        rs = [_system_value(c, depth + 1) for c in parts]
        if kind == "series":
            return float(np.prod(rs))
        return float(1 - np.prod([1 - r for r in rs]))
    raise ValueError(
        "Describe the system with numbers (component reliabilities) and blocks such as "
        "{'series': [...]}, {'parallel': [...]} or {'k_of_n': (2, [...])}."
    )


def _k_of_n(k: int, rs: list[float]) -> float:
    """Chance that at least k of the components work (components may differ)."""
    dist = np.zeros(len(rs) + 1)
    dist[0] = 1.0
    for r in rs:
        dist[1:] = dist[1:] * (1 - r) + dist[:-1] * r
        dist[0] *= 1 - r
    return float(dist[k:].sum())


def system_reliability(structure: Any) -> OpsReport:
    """Reliability of a system built from components in series, parallel and k-out-of-n blocks.

    Parameters
    ----------
    structure : float or dict
        Component reliabilities combined with blocks, nested as deep as needed:

        - ``{"series": [0.99, 0.95]}`` - works only if every part works;
        - ``{"parallel": [0.9, 0.9]}`` - works if any part works (redundancy);
        - ``{"k_of_n": (2, [0.9, 0.9, 0.9])}`` - works if at least 2 of 3 work.

    Examples
    --------
    >>> import plainmetrics as pm
    >>> pm.system_reliability({"series": [0.99, {"parallel": [0.9, 0.9]}]}).values["reliability"]  # doctest: +SKIP
    0.9801
    """
    r = _system_value(structure)
    lines = [
        M(
            "The system works with probability {r} ({p}%); it fails with probability {q}.",
            "Sistem bekerja dengan peluang {r} ({p}%); gagal dengan peluang {q}.",
            r=fmt(r, 6),
            p=fmt(100 * r, 3),
            q=fmt(1 - r, 6),
        ),
        M(
            "Series parts multiply, so the weakest part limits the system; parallel (redundant) parts raise it.",
            "Komponen seri dikalikan, sehingga komponen terlemah membatasi sistem; komponen paralel (redundan) menaikkannya.",
        ),
    ]
    return ops_report(
        method=("System reliability", "Keandalan sistem"),
        about=(
            "Combines component reliabilities into the reliability of the whole system.",
            "Menggabungkan keandalan komponen menjadi keandalan seluruh sistem.",
        ),
        sections=[Section(("System", "Sistem"), list(lines))],
        values={"reliability": r, "unreliability": 1 - r},
    )


def availability(mtbf: float, mttr: float, mldt: float = 0.0) -> OpsReport:
    """Availability: the share of time a repairable system is ready to use.

    Parameters
    ----------
    mtbf : float
        Mean time between failures.
    mttr : float
        Mean time to repair.
    mldt : float, default 0
        Mean logistics delay time (waiting for parts or people). With it the
        result is operational rather than inherent availability.
    """
    up = positive(mtbf, "mtbf")
    down = positive(mttr, "mttr", allow_zero=True) + positive(mldt, "mldt", allow_zero=True)
    a = up / (up + down)
    lines = [
        M(
            "Availability {a}%: out of every 1,000 hours the system is down about {d} hours.",
            "Ketersediaan {a}%: dari setiap 1.000 jam sistem mati sekitar {d} jam.",
            a=fmt(100 * a, 3),
            d=fmt(1000 * (1 - a), 1),
        ),
        M(
            "To raise it, make failures rarer (higher MTBF) or repairs faster (lower MTTR, spare parts on hand).",
            "Untuk menaikkannya, buat kegagalan lebih jarang (MTBF lebih tinggi) atau perbaikan lebih cepat (MTTR lebih rendah, suku cadang tersedia).",
        ),
    ]
    return ops_report(
        method=("Availability", "Ketersediaan (availability)"),
        about=(
            "The share of time a repairable system is up and ready to use.",
            "Bagian waktu sebuah sistem yang dapat diperbaiki berada dalam keadaan siap pakai.",
        ),
        sections=[Section(("Availability", "Ketersediaan"), list(lines))],
        values={"availability": a, "downtime_per_1000": 1000 * (1 - a)},
    )


def crow_amsaa(failure_times: Any, end_time: float | None = None) -> OpsReport:
    """Reliability growth: is a system failing less often as it is improved? (Crow-AMSAA)

    Parameters
    ----------
    failure_times : list
        Cumulative operating time at each failure, in order.
    end_time : float, optional
        Total test time if the test ran on after the last failure (a
        time-terminated test). By default the test ended at the last failure.

    Notes
    -----
    The unbiased power-law (NHPP) estimates of MIL-HDBK-189C: beta =
    (n - 1) / sum(ln(T / t_i)) for a time-terminated test and
    (n - 2) / sum over the first n - 1 failures for a test that ends at a
    failure; lambda = n / T^beta; the current (instantaneous) MTBF is
    1 / (lambda beta T^(beta - 1)).
    """
    t = numbers(failure_times, "failure_times", min_size=3, strictly_positive=True)
    if np.any(np.diff(t) < 0):
        raise ValueError("failure_times must be cumulative times in increasing order.")
    n = t.size
    if end_time is None:
        t_end = float(t[-1])
        beta = (n - 2) / float(np.sum(np.log(t_end / t[:-1])))
    else:
        t_end = positive(end_time, "end_time")
        if t[-1] > t_end:
            raise ValueError("end_time cannot be before the last failure.")
        beta = (n - 1) / float(np.sum(np.log(t_end / t)))
    lam = n / t_end**beta
    inst = 1 / (lam * beta * t_end ** (beta - 1))
    growing = beta < 1
    lines = [
        M(
            "Growth slope beta = {b}: {what}.",
            "Kemiringan pertumbuhan beta = {b}: {what}.",
            b=fmt(beta, 3),
            what=M(
                "failures are getting rarer, the fixes are working",
                "kegagalan makin jarang, perbaikan berhasil",
            )
            if growing
            else M("failures are not getting rarer", "kegagalan tidak makin jarang"),
        ),
        M(
            "Current MTBF at time {T}: {m} (average so far {avg}).",
            "MTBF saat ini pada waktu {T}: {m} (rata-rata sejauh ini {avg}).",
            T=fmt(t_end, 2),
            m=fmt(inst, 2),
            avg=fmt(t_end / n, 2),
        ),
    ]
    return ops_report(
        method=("Crow-AMSAA reliability growth", "Pertumbuhan keandalan Crow-AMSAA"),
        about=(
            "Tracks whether the time between failures grows as design fixes are made during testing.",
            "Memantau apakah waktu antarkegagalan makin panjang seiring perbaikan desain selama pengujian.",
        ),
        sections=[Section(("Reliability growth", "Pertumbuhan keandalan"), list(lines))],
        values={
            "beta": beta,
            "lambda": lam,
            "current_mtbf": inst,
            "cumulative_mtbf": t_end / n,
            "end_time": t_end,
        },
    )
