"""Uncertainty and structural reliability: propagation, sampling designs, sensitivity, FORM, fault trees (added in 0.5.0).

Built once for civil, mechanical, aerospace/space, petroleum, mining, chemical and
geotechnical work. Plain random Monte Carlo lives in the engineering & operations
part (``pm.monte_carlo``); this module adds what sits around it:

- :func:`latin_hypercube`: a sampling design that covers every input's range evenly;
- :func:`propagate`: how input uncertainty carries into a result (first-order Taylor
  rule, as in the GUM, or Latin hypercube sampling);
- :func:`sobol_indices`: which inputs drive the spread (first-order and total effects);
- :func:`stress_strength`: chance that the load beats the strength, safety factor
  and reliability index;
- :func:`form`: first-order reliability method (Hasofer-Lind / Rackwitz-Fiessler);
- :func:`fault_tree`: top-event probability, minimal cut sets and importance.

Inputs are described the same way everywhere (see :func:`latin_hypercube`).
Checked against closed-form results (normal stress-strength, the GUM product rule),
the Ishigami function's known Sobol indices (Saltelli et al., 2008, *Global
Sensitivity Analysis*) and textbook FORM examples.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import qmc

from ._field_core import (
    FieldReport,
    Section,
    fmt,
    line,
    make_report,
    numbers,
    positive_number,
    problem,
)

__all__ = [
    "Distribution",
    "fault_tree",
    "form",
    "latin_hypercube",
    "propagate",
    "sobol_indices",
    "stress_strength",
]

MAX_SAMPLES = 2_000_000


# --------------------------------------------------------------------------------------------------
# Describing inputs
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Distribution:
    """One uncertain input. Build it from a spec with :func:`_parse` (see :func:`latin_hypercube`)."""

    kind: str
    a: float
    b: float = 0.0
    c: float = 0.0

    def frozen(self) -> Any:
        if self.kind == "normal":
            return stats.norm(self.a, self.b)
        if self.kind == "lognormal":
            m, s = self.a, self.b
            sl = np.sqrt(np.log(1 + (s / m) ** 2))
            return stats.lognorm(s=sl, scale=m / np.sqrt(1 + (s / m) ** 2))
        if self.kind == "uniform":
            return stats.uniform(self.a, self.b - self.a)
        if self.kind == "triangular":
            lo, mode, hi = self.a, self.b, self.c
            return stats.triang((mode - lo) / (hi - lo), loc=lo, scale=hi - lo)
        if self.kind == "gumbel":
            beta = self.b * np.sqrt(6) / np.pi
            return stats.gumbel_r(self.a - 0.5772156649 * beta, beta)
        return None  # constant

    @property
    def mean(self) -> float:
        return (
            self.a
            if self.kind in ("normal", "lognormal", "gumbel", "constant")
            else float(self.frozen().mean())
        )

    @property
    def sd(self) -> float:
        if self.kind in ("normal", "lognormal", "gumbel"):
            return self.b
        if self.kind == "constant":
            return 0.0
        return float(self.frozen().std())

    def ppf(self, u: np.ndarray) -> np.ndarray:
        if self.kind == "constant":
            return np.full(np.shape(u), self.a)
        return np.asarray(self.frozen().ppf(u))

    def cdf(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.frozen().cdf(x))

    def pdf(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.frozen().pdf(x))


def _parse(name: str, spec: Any) -> Distribution:
    """Turn a user's description of an input into a :class:`Distribution`."""
    bad = problem(
        f"Input {name!r}: describe it as a number (fixed), (mean, sd) for a bell curve, a tuple such as "
        "('uniform', 1, 2) or a dict such as {'dist': 'uniform', 'low': 1, 'high': 2}. Kinds: normal, lognormal, uniform, triangular, gumbel.",
        f"Input {name!r}: jelaskan sebagai angka (tetap), (rata-rata, sd) untuk kurva lonceng, tuple seperti "
        "('uniform', 1, 2) atau dict seperti {'dist': 'uniform', 'low': 1, 'high': 2}. Jenis: normal, lognormal, uniform, triangular, gumbel.",
    )
    if isinstance(spec, Distribution):
        return spec
    if isinstance(spec, (int, float)) and not isinstance(spec, bool):
        if not np.isfinite(spec):
            raise bad
        return Distribution("constant", float(spec))
    if isinstance(spec, (tuple, list)) and spec and isinstance(spec[0], str):
        # The tuple form shared with pm.monte_carlo: ("normal", mean, sd), ("uniform", low, high),
        # ("triangular", low, mode, high), ("lognormal", mean, sd), ("gumbel", mean, sd).
        keys = {"uniform": ("low", "high"), "triangular": ("low", "mode", "high")}.get(
            spec[0].lower(), ("mean", "sd")
        )
        if len(spec) != len(keys) + 1:
            raise bad
        return _parse(name, {"dist": spec[0], **dict(zip(keys, spec[1:], strict=True))})
    if isinstance(spec, (tuple, list)) and len(spec) == 2:
        try:
            return Distribution("normal", float(spec[0]), positive_number(spec[1], f"sd of {name}"))
        except (TypeError, ValueError) as exc:
            raise bad from exc
    if not isinstance(spec, Mapping) or "dist" not in spec:
        raise bad
    kind = str(spec["dist"]).lower()
    try:
        if kind in ("normal", "lognormal", "gumbel"):
            mean = float(spec["mean"])
            sd = positive_number(spec["sd"], f"sd of {name}")
            if kind == "lognormal" and mean <= 0:
                raise problem(
                    f"A lognormal input ({name}) needs a mean above 0.",
                    f"Input lognormal ({name}) memerlukan rata-rata di atas 0.",
                )
            return Distribution(kind, mean, sd)
        if kind == "uniform":
            lo, hi = float(spec["low"]), float(spec["high"])
            if not lo < hi:
                raise problem(f"{name}: low must be below high.", f"{name}: low harus di bawah high.")
            return Distribution(kind, lo, hi)
        if kind == "triangular":
            lo, mode, hi = float(spec["low"]), float(spec["mode"]), float(spec["high"])
            if not lo <= mode <= hi or lo == hi:
                raise problem(f"{name}: need low <= mode <= high.", f"{name}: perlu low <= mode <= high.")
            return Distribution(kind, lo, mode, hi)
    except KeyError as exc:
        raise bad from exc
    raise bad


def _inputs(inputs: Mapping[str, Any]) -> dict[str, Distribution]:
    if not isinstance(inputs, Mapping) or not inputs:
        raise problem(
            "inputs must be a dict such as {'load': (100, 10), 'area': 2.5}.",
            "inputs harus dict seperti {'load': (100, 10), 'area': 2.5}.",
        )
    return {str(k): _parse(str(k), v) for k, v in inputs.items()}


def _n(n: int, name: str = "n") -> int:
    n = int(n)
    if not 10 <= n <= MAX_SAMPLES:
        raise problem(
            f"{name} must be between 10 and {MAX_SAMPLES:,}.",
            f"{name} harus antara 10 dan {MAX_SAMPLES:,}.",
        )
    return n


def _call(func: Callable[..., Any], samples: Mapping[str, np.ndarray]) -> np.ndarray:
    try:
        with np.errstate(all="ignore"):
            out = np.asarray(func(**samples), dtype=float)
    except TypeError as exc:
        raise problem(
            "The function must take the input names as arguments, for example def f(load, area): return load / area.",
            "Fungsi harus menerima nama input sebagai argumen, misalnya def f(load, area): return load / area.",
        ) from exc
    size = len(next(iter(samples.values())))
    if out.shape == ():
        out = np.full(size, float(out))
    if out.shape != (size,):
        raise problem(
            "The function must give one number per row of inputs; use NumPy operations (np.sqrt, *, /), not math.",
            "Fungsi harus memberi satu angka per baris input; pakai operasi NumPy (np.sqrt, *, /), bukan math.",
        )
    return out


def _lhs_unit(n: int, d: int, seed: int | None) -> np.ndarray:
    return np.asarray(qmc.LatinHypercube(d=d, seed=seed).random(n))


def latin_hypercube(inputs: Mapping[str, Any], n: int = 100, seed: int | None = None) -> pd.DataFrame:
    """Latin hypercube sample: n rows where every input's range is cut into n equal-chance slices, each used once.

    Parameters
    ----------
    inputs : dict
        One entry per input. Each value is one of:

        - a number: fixed;
        - ``(mean, sd)``: a bell curve (normal);
        - ``{"dist": "normal", "mean": m, "sd": s}``;
        - ``{"dist": "lognormal", "mean": m, "sd": s}`` (mean and sd of the value itself);
        - ``{"dist": "uniform", "low": a, "high": b}``;
        - ``{"dist": "triangular", "low": a, "mode": c, "high": b}``;
        - ``{"dist": "gumbel", "mean": m, "sd": s}`` (for yearly maxima such as wind loads).
    n : int, default 100
    seed : int, optional
        Fix it to get the same sample again.

    Returns
    -------
    DataFrame
        One column per input. Far fewer rows are needed than with plain random
        sampling for the same accuracy of means and spreads.
    """
    dists = _inputs(inputs)
    n = _n(n)
    u = _lhs_unit(n, len(dists), seed)
    return pd.DataFrame({k: d.ppf(u[:, i]) for i, (k, d) in enumerate(dists.items())})


# --------------------------------------------------------------------------------------------------
# Propagation
# --------------------------------------------------------------------------------------------------


def _gradient(func: Callable[..., Any], dists: dict[str, Distribution]) -> np.ndarray:
    names = list(dists)
    mu = np.array([dists[k].mean for k in names])
    grad = np.zeros(mu.size)
    for i, k in enumerate(names):
        h = 1e-6 * max(abs(mu[i]), 1.0) if dists[k].sd == 0 else 1e-4 * dists[k].sd
        up = mu.copy()
        dn = mu.copy()
        up[i] += h
        dn[i] -= h
        fu = _call(func, {n: np.array([up[j]]) for j, n in enumerate(names)})[0]
        fd = _call(func, {n: np.array([dn[j]]) for j, n in enumerate(names)})[0]
        with np.errstate(all="ignore"):
            grad[i] = (fu - fd) / (2 * h)
    return grad


def propagate(
    func: Callable[..., Any],
    inputs: Mapping[str, Any],
    method: str = "lhs",
    n: int = 10_000,
    seed: int | None = None,
    correlation: Any = None,
    limit: float | None = None,
) -> FieldReport:
    """How the uncertainty in the inputs carries into a result.

    Parameters
    ----------
    func : callable
        The formula, taking the inputs by name and working on NumPy arrays, for
        example ``lambda load, area: load / area``.
    inputs : dict
        As in :func:`latin_hypercube`.
    method : {"lhs", "taylor"}, default "lhs"
        "taylor": the first-order rule of the GUM (law of propagation of
        uncertainty): fast, exact for straight-line formulas, approximate
        otherwise. "lhs": run the formula on a Latin hypercube sample: works for
        any formula and gives percentiles.
    n : int, default 10000
        Sample size for "lhs".
    seed : int, optional
    correlation : 2-D array, optional
        Correlation between the inputs (in the order given). Used by "taylor";
        for "lhs" it is applied with a normal copula.
    limit : float, optional
        A value the result must stay below (for example an allowed stress);
        "lhs" then reports the chance of going over it.

    Returns
    -------
    FieldReport
        ``.values``: ``mean``, ``sd`` and, for "lhs", ``p05``, ``p50``, ``p95``
        (and ``p_exceed`` with ``limit``). ``.tables["contributions"]`` shows
        which inputs add most to the spread.
    """
    from ._field_core import choice

    method = choice(method, ("lhs", "taylor"), "method")
    dists = _inputs(inputs)
    names = list(dists)
    d = len(names)
    sds = np.array([dists[k].sd for k in names])
    corr = np.eye(d) if correlation is None else np.asarray(correlation, dtype=float)
    if corr.shape != (d, d) or not np.allclose(corr, corr.T) or not np.allclose(np.diag(corr), 1):
        raise problem(
            f"correlation must be a symmetric {d} x {d} table with 1s on the diagonal.",
            f"correlation harus tabel simetris {d} x {d} dengan angka 1 di diagonal.",
        )
    if np.any(np.linalg.eigvalsh(corr) < -1e-10):
        raise problem(
            "correlation is not a valid correlation table.", "correlation bukan tabel korelasi yang sah."
        )
    grad = _gradient(func, dists)
    cov = np.outer(sds, sds) * corr
    var_t = float(grad @ cov @ grad)
    contrib_t = grad**2 * sds**2
    values: dict[str, Any] = {}
    sample = None
    if method == "taylor":
        mean = float(_call(func, {k: np.array([dists[k].mean]) for k in names})[0])
        sd = float(np.sqrt(max(var_t, 0.0)))
        share = contrib_t / contrib_t.sum() if contrib_t.sum() > 0 else np.zeros(d)
        ctab = pd.DataFrame({"input": names, "sensitivity": grad, "sd": sds, "share_of_variance": share})
        values.update({"mean": mean, "sd": sd})
    else:
        n = _n(n)
        u = _lhs_unit(n, d, seed)
        if correlation is not None:
            z = stats.norm.ppf(u) @ np.linalg.cholesky(corr + 1e-12 * np.eye(d)).T
            u = stats.norm.cdf(z)
        sample = {k: dists[k].ppf(u[:, i]) for i, k in enumerate(names)}
        y = _call(func, sample)
        if not np.all(np.isfinite(y)):
            raise problem(
                "The formula gave missing or infinite results for some inputs (for example a division by 0). Narrow the input ranges.",
                "Rumus memberi hasil kosong atau tak hingga untuk sebagian input (misalnya pembagian dengan 0). Persempit rentang input.",
            )
        mean, sd = float(y.mean()), float(y.std(ddof=1))
        rho = np.array([float(stats.spearmanr(sample[k], y)[0]) if dists[k].sd > 0 else 0.0 for k in names])
        r2 = np.nan_to_num(rho**2)
        ctab = pd.DataFrame(
            {
                "input": names,
                "rank_correlation": rho,
                "share_of_variance": r2 / r2.sum() if r2.sum() > 0 else r2,
            }
        )
        values.update(
            {
                "mean": mean,
                "sd": sd,
                "p05": float(np.quantile(y, 0.05)),
                "p50": float(np.quantile(y, 0.5)),
                "p95": float(np.quantile(y, 0.95)),
                "taylor_sd": float(np.sqrt(max(var_t, 0.0))),
                "sample": y,
            }
        )
        if limit is not None:
            values["p_exceed"] = float(np.mean(y > float(limit)))
    top = ctab.iloc[int(np.argmax(ctab["share_of_variance"].to_numpy()))]["input"]
    lines = [
        line(
            "Result = {m} with a standard deviation of {s} (a {cv}% spread).",
            "Hasil = {m} dengan simpangan baku {s} (sebaran {cv}%).",
            m=fmt(values["mean"]),
            s=fmt(values["sd"]),
            cv=fmt(100 * values["sd"] / abs(values["mean"]), 1) if values["mean"] != 0 else "n/a",
        ),
        line(
            "The input that adds most to the spread is {top}: measure or control it better first.",
            "Input yang paling menambah sebaran adalah {top}: ukur atau kendalikan lebih baik terlebih dahulu.",
            top=top,
        ),
    ]
    if method == "lhs":
        lines.insert(
            1,
            line(
                "90% of results fall between {a} and {b}.",
                "90% hasil berada antara {a} dan {b}.",
                a=fmt(values["p05"]),
                b=fmt(values["p95"]),
            ),
        )
        if abs(values["taylor_sd"] - values["sd"]) > 0.1 * values["sd"]:
            lines.append(
                line(
                    "The quick Taylor rule would give sd = {t}, more than 10% off: the formula bends, so keep the sampling result.",
                    "Aturan Taylor cepat memberi sd = {t}, meleset lebih dari 10%: rumusnya melengkung, jadi pakai hasil sampling.",
                    t=fmt(values["taylor_sd"]),
                )
            )
        if "p_exceed" in values:
            lines.append(
                line(
                    "Chance of going over the limit {lim}: {p}.",
                    "Peluang melewati batas {lim}: {p}.",
                    lim=fmt(float(limit)) if limit is not None else "",
                    p=fmt(values["p_exceed"]),
                )
            )

    def draw(ax: Any, **_: Any) -> None:
        if sample is not None:
            ax.hist(values["sample"], bins=50)
            ax.set_xlabel("Result")
        else:
            ax.barh(ctab["input"], ctab["share_of_variance"])
            ax.set_xlabel("Share of variance")

    return make_report(
        (
            "Uncertainty propagation ("
            + ("first-order Taylor / GUM" if method == "taylor" else "Latin hypercube")
            + ")",
            "Perambatan ketidakpastian ("
            + ("Taylor orde pertama / GUM" if method == "taylor" else "Latin hypercube")
            + ")",
        ),
        (
            "Shows how sure you can be of a calculated result when the inputs are not known exactly.",
            "Menunjukkan seberapa pasti hasil perhitungan ketika input tidak diketahui dengan tepat.",
        ),
        [Section(("Result", "Hasil"), lines, ctab)],
        values=values,
        tables={"contributions": ctab},
        plotter=draw,
    )


def sobol_indices(
    func: Callable[..., Any], inputs: Mapping[str, Any], n: int = 8192, seed: int | None = None
) -> FieldReport:
    """Sobol sensitivity indices: the share of the result's variance due to each input.

    First-order index S1: the share from the input alone. Total index ST: the
    share including its interactions with the others. ST - S1 large means the
    input matters mainly through interactions. Uses the Saltelli (2010) estimator
    for S1 and the Jansen estimator for ST on a scrambled Sobol sequence;
    ``n * (inputs + 2)`` runs of the formula.
    """
    dists = _inputs(inputs)
    names = [k for k, v in dists.items() if v.kind != "constant"]
    fixed = {k: v for k, v in dists.items() if v.kind == "constant"}
    d = len(names)
    if d < 2:
        raise problem(
            "Sobol indices need at least two uncertain inputs.",
            "Indeks Sobol memerlukan paling sedikit dua input tidak pasti.",
        )
    n = _n(n)
    base = qmc.Sobol(d=2 * d, scramble=True, seed=seed).random(n)
    eps = 1e-12
    base = np.clip(base, eps, 1 - eps)
    a_u, b_u = base[:, :d], base[:, d:]

    def run(u: np.ndarray) -> np.ndarray:
        s = {k: dists[k].ppf(u[:, i]) for i, k in enumerate(names)}
        s.update({k: np.full(u.shape[0], v.a) for k, v in fixed.items()})
        return _call(func, s)

    fa, fb = run(a_u), run(b_u)
    var = float(np.var(np.concatenate([fa, fb]), ddof=1))
    if var == 0:
        raise problem(
            "The result does not vary, so there is nothing to explain.",
            "Hasil tidak bervariasi, sehingga tidak ada yang perlu dijelaskan.",
        )
    rows = []
    for i, k in enumerate(names):
        ab = a_u.copy()
        ab[:, i] = b_u[:, i]
        fab = run(ab)
        s1 = float(np.mean(fb * (fab - fa)) / var)
        st = float(0.5 * np.mean((fa - fab) ** 2) / var)
        rows.append({"input": k, "S1": s1, "ST": st, "interaction": st - s1})
    tab = pd.DataFrame(rows).sort_values("ST", ascending=False).reset_index(drop=True)
    top = tab.iloc[0]

    def draw(ax: Any, **_: Any) -> None:
        y = np.arange(len(tab))
        ax.barh(y - 0.2, tab["S1"], height=0.4, label="first-order S1")
        ax.barh(y + 0.2, tab["ST"], height=0.4, label="total ST")
        ax.set_yticks(y, tab["input"])
        ax.legend()

    return make_report(
        ("Sobol sensitivity indices", "Indeks sensitivitas Sobol"),
        (
            "Splits the spread of the result into pieces that belong to each input.",
            "Membagi sebaran hasil menjadi bagian milik setiap input.",
        ),
        [
            Section(
                ("Which inputs matter", "Input mana yang berpengaruh"),
                [
                    line(
                        "{k} matters most: {s1}% of the variance alone, {st}% with interactions.",
                        "{k} paling berpengaruh: {s1}% varians sendiri, {st}% dengan interaksi.",
                        k=top["input"],
                        s1=fmt(100 * float(top["S1"]), 0),
                        st=fmt(100 * float(top["ST"]), 0),
                    ),
                    line(
                        "Inputs with a total index near 0 can be fixed at their typical value without changing the result.",
                        "Input dengan indeks total mendekati 0 dapat ditetapkan pada nilai khasnya tanpa mengubah hasil.",
                    ),
                    line(
                        "Indices are estimates; small negative values mean 'about 0'.",
                        "Indeks adalah taksiran; nilai negatif kecil berarti 'sekitar 0'.",
                    ),
                ],
                tab,
            )
        ],
        values={
            "variance": var,
            **{f"S1_{r['input']}": r["S1"] for _, r in tab.iterrows()},
            **{f"ST_{r['input']}": r["ST"] for _, r in tab.iterrows()},
        },
        tables={"indices": tab},
        plotter=draw,
    )


# --------------------------------------------------------------------------------------------------
# Structural reliability
# --------------------------------------------------------------------------------------------------


def _interference_samples(r: np.ndarray, s: np.ndarray) -> float:
    """P(S < R) for independent samples: average over all pairs, computed by sorting."""
    s_sorted = np.sort(s)
    return float(np.mean(np.searchsorted(s_sorted, r, side="left") / s_sorted.size))


def stress_strength(strength: Any, stress: Any) -> FieldReport:
    """Stress-strength interference: the chance that the load (stress) is larger than the strength.

    Parameters
    ----------
    strength, stress : (mean, sd), dict, or array-like of measurements
        As in :func:`latin_hypercube`. Two bell curves give the exact answer
        Phi((mean_R - mean_S) / sqrt(sd_R^2 + sd_S^2)); two lognormals use the
        exact lognormal formula; anything else is computed numerically.

    Returns
    -------
    FieldReport
        ``.values``: ``reliability``, ``p_failure``, ``beta`` (reliability index),
        ``safety_factor`` (mean strength / mean stress) and ``safety_margin``.
    """

    def as_dist(v: Any, name: str) -> Distribution | np.ndarray:
        if isinstance(v, (tuple, Mapping, Distribution)) or (
            isinstance(v, list) and len(v) == 2 and name == ""
        ):
            return _parse(name, v)
        return numbers(v, name, min_n=10)

    rr = as_dist(strength, "strength")
    ss = as_dist(stress, "stress")
    method = "numerical"
    if isinstance(rr, Distribution) and isinstance(ss, Distribution):
        mr, sr, ms, s_s = rr.mean, rr.sd, ss.mean, ss.sd
        if rr.kind == ss.kind == "normal":
            beta = float((mr - ms) / np.sqrt(sr**2 + s_s**2))
            rel = float(stats.norm.cdf(beta))
            method = "exact (normal)"
        elif rr.kind == ss.kind == "lognormal":
            vr, vs = np.log(1 + (sr / mr) ** 2), np.log(1 + (s_s / ms) ** 2)
            beta = float((np.log(mr / ms) - 0.5 * (vr - vs)) / np.sqrt(vr + vs))
            rel = float(stats.norm.cdf(beta))
            method = "exact (lognormal)"
        else:
            from scipy import integrate

            lo = min(rr.ppf(np.array([1e-10]))[0], ss.ppf(np.array([1e-10]))[0])
            hi = max(rr.ppf(np.array([1 - 1e-10]))[0], ss.ppf(np.array([1 - 1e-10]))[0])
            rel = float(
                integrate.quad(
                    lambda v: float(ss.cdf(np.array([v]))[0] * rr.pdf(np.array([v]))[0]), lo, hi, limit=200
                )[0]
            )
            beta = float(stats.norm.ppf(rel))
    else:
        r_s = rr if isinstance(rr, np.ndarray) else rr.ppf(_lhs_unit(20000, 1, 1)[:, 0])
        s_s_ = ss if isinstance(ss, np.ndarray) else ss.ppf(_lhs_unit(20000, 1, 2)[:, 0])
        rel = _interference_samples(r_s, s_s_)
        mr, sr, ms, s_s = (
            float(r_s.mean()),
            float(r_s.std(ddof=1)),
            float(s_s_.mean()),
            float(s_s_.std(ddof=1)),
        )
        beta = float(stats.norm.ppf(min(max(rel, 1e-15), 1 - 1e-15)))
        method = "from data"
    pf = 1 - rel
    sf = mr / ms if ms != 0 else float("inf")
    lines = [
        line(
            "Chance of failure = {pf} (about 1 in {one}); reliability = {rel}.",
            "Peluang gagal = {pf} (sekitar 1 dari {one}); keandalan = {rel}.",
            pf=fmt(pf),
            one=fmt(1 / pf, 0) if pf > 0 else "never",
            rel=fmt(rel, 4),
        ),
        line(
            "Reliability index beta = {b}. Many design codes aim for 3 to 4 or more for buildings and bridges.",
            "Indeks keandalan beta = {b}. Banyak kode desain menargetkan 3 sampai 4 atau lebih untuk gedung dan jembatan.",
            b=fmt(float(beta), 2),
        ),
        line(
            "Central safety factor = {sf}. A safety factor above 1 does not by itself mean safe: the spreads matter too.",
            "Faktor keamanan pusat = {sf}. Faktor keamanan di atas 1 belum tentu aman: sebarannya juga penting.",
            sf=fmt(sf, 2),
        ),
    ]
    return make_report(
        ("Stress-strength interference", "Interferensi tegangan-kekuatan"),
        (
            "Compares the spread of the load with the spread of the strength to find the chance that the load wins.",
            "Membandingkan sebaran beban dengan sebaran kekuatan untuk mencari peluang beban lebih besar.",
        ),
        [Section(("Result", "Hasil"), lines)],
        values={
            "reliability": rel,
            "p_failure": pf,
            "beta": float(beta),
            "safety_factor": sf,
            "safety_margin": mr - ms,
            "method": method,
        },
    )


def form(
    limit_state: Callable[..., Any],
    inputs: Mapping[str, Any],
    max_iter: int = 100,
    tol: float = 1e-6,
) -> FieldReport:
    """First-order reliability method (FORM): reliability index and chance of failure.

    Parameters
    ----------
    limit_state : callable
        g(inputs) in NumPy: above 0 is safe, below 0 is failure. For example
        ``lambda R, S: R - S`` or ``lambda fy, Z, M: fy * Z - M``.
    inputs : dict
        Independent inputs as in :func:`latin_hypercube` (each is mapped to the
        standard normal space through its own distribution, the Rackwitz-Fiessler
        transformation).

    Returns
    -------
    FieldReport
        ``.values``: ``beta``, ``p_failure`` (= Phi(-beta)), ``iterations`` and the
        design point (most likely failure point) per input; ``.tables["importance"]``
        gives each input's share (alpha squared).
    """
    dists = _inputs(inputs)
    names = list(dists)
    rand = [k for k in names if dists[k].kind != "constant"]
    if not rand:
        raise problem(
            "FORM needs at least one uncertain input.",
            "FORM memerlukan paling sedikit satu input tidak pasti.",
        )

    def to_x(u: np.ndarray) -> dict[str, np.ndarray]:
        x = {k: np.array([dists[k].a]) for k in names if dists[k].kind == "constant"}
        for i, k in enumerate(rand):
            x[k] = dists[k].ppf(stats.norm.cdf(np.array([u[i]])))
        return x

    def g(u: np.ndarray) -> float:
        return float(_call(limit_state, to_x(u))[0])

    from scipy import optimize

    u = np.zeros(len(rand))
    g0 = g(u)
    scale = max(abs(g0), 1e-12)
    # Hasofer-Lind / Rackwitz-Fiessler steps first (fast for most problems) ...
    it = 0
    converged = False
    for it in range(1, int(max_iter) + 1):  # noqa: B007 - read after the loop
        gu = g(u)
        h = 1e-6
        grad = np.array([(g(u + h * e) - g(u - h * e)) / (2 * h) for e in np.eye(u.size)])
        norm = float(np.linalg.norm(grad))
        if norm == 0:
            raise problem(
                "The limit state does not change with the inputs, so FORM cannot search.",
                "Fungsi batas tidak berubah terhadap input, sehingga FORM tidak dapat mencari.",
            )
        u_new = (grad @ u - gu) / norm**2 * grad
        step = float(np.linalg.norm(u_new - u))
        u = u_new
        if step < tol * max(1.0, float(np.linalg.norm(u))) and abs(g(u)) < 1e-6 * scale:
            converged = True
            break
    if not converged:
        # ... and when they keep jumping, the same problem as a constrained minimum:
        # the point on g = 0 closest to the origin.
        res = optimize.minimize(
            lambda v: 0.5 * float(v @ v),
            u if np.all(np.isfinite(u)) and np.linalg.norm(u) < 50 else np.full(len(rand), 0.1),
            jac=lambda v: v,
            constraints=[{"type": "eq", "fun": lambda v: g(v) / scale}],
            method="SLSQP",
            options={"maxiter": 500, "ftol": 1e-12},
        )
        u = np.asarray(res.x, dtype=float)
        converged = bool(res.success and abs(g(u)) < 1e-6 * scale)
    beta = float(np.linalg.norm(u)) * (1 if g0 > 0 else -1)
    pf = float(stats.norm.cdf(-beta))
    alpha = -u / np.linalg.norm(u) * (1 if g0 > 0 else -1) if np.linalg.norm(u) > 0 else np.zeros_like(u)
    xstar = to_x(u)
    imp = pd.DataFrame(
        {
            "input": rand,
            "design_point": [float(xstar[k][0]) for k in rand],
            "mean": [dists[k].mean for k in rand],
            "importance": alpha**2,
        }
    )
    lines = [
        line(
            "Reliability index beta = {b}; chance of failure = {pf}.",
            "Indeks keandalan beta = {b}; peluang gagal = {pf}.",
            b=fmt(beta, 3),
            pf=fmt(pf),
        ),
        line(
            "The most likely way to fail is at the design point in the table; the input with the largest importance drives failure.",
            "Cara gagal yang paling mungkin ada pada titik desain di tabel; input dengan kepentingan terbesar paling mendorong kegagalan.",
        ),
        line(
            "FORM treats the failure boundary as straight near that point. If the boundary curves a lot, check pf with Monte Carlo (pm.propagate with limit=).",
            "FORM menganggap batas kegagalan lurus di dekat titik itu. Jika batasnya sangat melengkung, periksa pf dengan Monte Carlo (pm.propagate dengan limit=).",
        ),
    ]
    if not converged:
        lines.append(
            line(
                "The search did not settle within {k} steps: treat beta with care.",
                "Pencarian tidak stabil dalam {k} langkah: perlakukan beta dengan hati-hati.",
                k=it,
            )
        )
    values: dict[str, Any] = {"beta": beta, "p_failure": pf, "iterations": it, "converged": converged}
    values.update({f"design_{k}": float(xstar[k][0]) for k in rand})
    return make_report(
        ("First-order reliability method (FORM)", "Metode keandalan orde pertama (FORM)"),
        (
            "Finds the most likely combination of inputs that causes failure and turns its distance into a chance of failure.",
            "Mencari kombinasi input paling mungkin yang menyebabkan kegagalan dan mengubah jaraknya menjadi peluang gagal.",
        ),
        [Section(("Result", "Hasil"), lines, imp)],
        values=values,
        tables={"importance": imp},
    )


# --------------------------------------------------------------------------------------------------
# Fault trees
# --------------------------------------------------------------------------------------------------

Gate = Any  # str (basic event) or (gate, child, child, ...)


def _events(tree: Gate, out: list[str]) -> None:
    if isinstance(tree, str):
        if tree not in out:
            out.append(tree)
        return
    if (
        not isinstance(tree, (tuple, list))
        or len(tree) < 3
        or str(tree[0]).lower() not in ("and", "or")
        and not str(tree[0]).lower().startswith(("vote", "k/"))
    ):
        raise problem(
            "A fault tree is a basic event name or a tuple such as ('or', 'pump fails', ('and', 'valve A', 'valve B')). "
            "Gates: 'and', 'or' or ('vote', k, ...) for k-out-of-n.",
            "Pohon kegagalan adalah nama kejadian dasar atau tuple seperti ('or', 'pompa gagal', ('and', 'katup A', 'katup B')). "
            "Gerbang: 'and', 'or', atau ('vote', k, ...) untuk k-dari-n.",
        )
    kids = tree[2:] if str(tree[0]).lower().startswith(("vote", "k/")) else tree[1:]
    for c in kids:
        _events(c, out)


def _eval(tree: Gate, state: Mapping[str, np.ndarray]) -> np.ndarray:
    if isinstance(tree, str):
        return state[tree]
    gate = str(tree[0]).lower()
    if gate.startswith(("vote", "k/")):
        k = int(tree[1])
        kids = [_eval(c, state) for c in tree[2:]]
        return np.asarray(np.sum(kids, axis=0) >= k)
    kids = [_eval(c, state) for c in tree[1:]]
    return np.asarray(np.logical_and.reduce(kids) if gate == "and" else np.logical_or.reduce(kids))


def _cut_sets(tree: Gate) -> list[frozenset[str]]:
    if isinstance(tree, str):
        return [frozenset([tree])]
    gate = str(tree[0]).lower()
    if gate.startswith(("vote", "k/")):
        k = int(tree[1])
        kids = list(tree[2:])
        expanded: Gate = (
            "or",
            *[("and", *combo) if len(combo) > 1 else combo[0] for combo in itertools.combinations(kids, k)],
        )
        return _cut_sets(expanded)
    parts = [_cut_sets(c) for c in tree[1:]]
    if gate == "or":
        sets = [s for p in parts for s in p]
    else:
        sets = [frozenset().union(*combo) for combo in itertools.product(*parts)]
    minimal = [s for s in set(sets) if not any(o < s for o in sets)]
    return sorted(minimal, key=lambda s: (len(s), sorted(s)))


def fault_tree(tree: Gate, probabilities: Mapping[str, float]) -> FieldReport:
    """Fault tree: chance of the top event from the chances of independent basic events.

    Parameters
    ----------
    tree : str or tuple
        Gates as nested tuples: ``("or", a, b, ...)``, ``("and", a, b, ...)`` or
        ``("vote", k, a, b, ...)`` (at least k of the n fail). Leaves are basic
        event names; a name may appear more than once.
    probabilities : dict
        Chance of each basic event (for example per year or per mission).

    Returns
    -------
    FieldReport
        ``.values["p_top"]`` (exact, by going through every combination of up to
        20 basic events), ``.tables["cut_sets"]`` (minimal cut sets with their
        chance) and ``.tables["importance"]`` (Birnbaum and Fussell-Vesely).
    """
    names: list[str] = []
    _events(tree, names)
    missing = [k for k in names if k not in probabilities]
    if missing:
        raise problem(
            f"Give a probability for every basic event; missing: {', '.join(missing)}.",
            f"Berikan peluang untuk setiap kejadian dasar; yang belum: {', '.join(missing)}.",
        )
    p = {}
    for k in names:
        v = float(probabilities[k])
        if not 0 <= v <= 1:
            raise problem(
                f"The chance of {k!r} must be between 0 and 1.", f"Peluang {k!r} harus antara 0 dan 1."
            )
        p[k] = v
    if len(names) > 20:
        raise problem(
            "Exact evaluation handles up to 20 different basic events; split the tree into parts.",
            "Perhitungan eksak menangani sampai 20 kejadian dasar berbeda; pecah pohon menjadi beberapa bagian.",
        )
    m = len(names)
    states = ((np.arange(2**m)[:, None] >> np.arange(m)[None, :]) & 1).astype(bool)
    probs = np.prod(np.where(states, [p[k] for k in names], [1 - p[k] for k in names]), axis=1)

    st = {k: states[:, i] for i, k in enumerate(names)}
    hit = _eval(tree, st)

    def top(event: str | None = None, value: bool = True) -> float:
        """P(top), or P(top | event happens) / P(top | event does not happen)."""
        if event is None:
            return float(np.sum(probs * hit))
        i = names.index(event)
        others = [j for j in range(m) if j != i]
        w = np.prod(
            np.where(states[:, others], [p[names[j]] for j in others], [1 - p[names[j]] for j in others]),
            axis=1,
        )
        mask = states[:, i] == value
        return float(np.sum(w[mask] * hit[mask]))

    ptop = top()
    cuts = _cut_sets(tree)
    ctab = pd.DataFrame(
        {
            "cut_set": [" + ".join(sorted(c)) for c in cuts],
            "order": [len(c) for c in cuts],
            "probability": [float(np.prod([p[k] for k in c])) for c in cuts],
        }
    ).sort_values("probability", ascending=False, ignore_index=True)
    rows = []
    for k in names:
        hi, lo = top(k, True), top(k, False)
        rows.append(
            {
                "event": k,
                "probability": p[k],
                "birnbaum": hi - lo,
                "fussell_vesely": (ptop - lo) / ptop if ptop > 0 else 0.0,
            }
        )
    itab = pd.DataFrame(rows).sort_values("fussell_vesely", ascending=False, ignore_index=True)
    single = ctab[ctab["order"] == 1]
    lines = [
        line(
            "Chance of the top event = {p} (about 1 in {one}).",
            "Peluang kejadian puncak = {p} (sekitar 1 dari {one}).",
            p=fmt(ptop),
            one=fmt(1 / ptop, 0) if ptop > 0 else "never",
        ),
        line(
            "{k} minimal cut set(s): the smallest groups of failures that cause the top event. The most likely is {c}.",
            "{k} himpunan potong minimal: kelompok kegagalan terkecil yang menyebabkan kejadian puncak. Yang paling mungkin adalah {c}.",
            k=len(ctab),
            c=ctab["cut_set"].iloc[0],
        ),
    ]
    if len(single):
        lines.append(
            line(
                "Single points of failure (one event alone is enough): {s}. Add redundancy there first.",
                "Titik kegagalan tunggal (satu kejadian saja cukup): {s}. Tambahkan redundansi di sana terlebih dahulu.",
                s=", ".join(single["cut_set"]),
            )
        )
    return make_report(
        ("Fault tree analysis", "Analisis pohon kegagalan"),
        (
            "Combines the chances of basic failures through AND and OR gates to find the chance of the top event.",
            "Menggabungkan peluang kegagalan dasar melalui gerbang AND dan OR untuk mencari peluang kejadian puncak.",
        ),
        [
            Section(("Top event", "Kejadian puncak"), lines, ctab),
            Section(
                ("Importance", "Kepentingan"),
                [
                    line(
                        "Fussell-Vesely: share of the top-event risk that involves the event. Birnbaum: how much the top chance changes if that event's chance changes.",
                        "Fussell-Vesely: bagian risiko kejadian puncak yang melibatkan kejadian itu. Birnbaum: seberapa besar peluang puncak berubah jika peluang kejadian itu berubah.",
                    )
                ],
                itab,
            ),
        ],
        values={"p_top": ptop, "n_cut_sets": len(ctab)},
        tables={"cut_sets": ctab, "importance": itab},
    )
