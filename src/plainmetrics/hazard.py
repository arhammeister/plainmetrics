"""Natural hazards: earthquakes, aftershocks, recurrence and slope failure (added in 0.5.0).

- :func:`b_value`: Gutenberg-Richter a and b values by maximum likelihood (Aki, 1965;
  Utsu, 1966) with the magnitude of completeness (maximum curvature) and the yearly
  rate of each magnitude;
- :func:`omori`: modified Omori law of aftershock decay, n(t) = K / (t + c)^p,
  by maximum likelihood (Ogata, 1983);
- :func:`recurrence`: chance of at least one event in a time window for a Poisson
  process (earthquakes, floods, eruptions), and the reverse;
- :func:`psha`: a basic probabilistic seismic hazard curve for one source zone with
  your own ground-motion model (Cornell, 1968; McGuire, 2004);
- :func:`slope_stability`: infinite-slope factor of safety with uncertain soil
  properties: chance of failure by Latin hypercube sampling and reliability index
  by FORM (reuses ``pm.propagate`` and ``pm.form``).

Checked against closed forms (the b-value estimator and its Shi & Bolt (1982)
standard error, Poisson probabilities, the infinite-slope equation in Duncan, Wright
& Brandon (2014), *Soil Strength and Slope Stability*) and simulation.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats

from ._field_core import (
    FieldReport,
    Section,
    fmt,
    line,
    make_report,
    numbers,
    positive_number,
    probability,
    problem,
)

__all__ = ["b_value", "omori", "psha", "recurrence", "slope_stability"]


def _mc_maxc(m: np.ndarray, dm: float) -> float:
    bins = np.round(m / dm) * dm
    vals, counts = np.unique(np.round(bins, 6), return_counts=True)
    return float(vals[int(np.argmax(counts))])


def b_value(
    magnitudes: Any,
    mc: float | None = None,
    dm: float = 0.1,
    years: float | None = None,
    correction: float = 0.2,
) -> FieldReport:
    """Gutenberg-Richter b value: how much more common small earthquakes are than large ones.

    Parameters
    ----------
    magnitudes : array-like
        Magnitudes in a catalogue.
    mc : float, optional
        Magnitude of completeness (smaller events are missed). Default: maximum
        curvature (the most frequent magnitude bin) plus ``correction``.
    dm : float, default 0.1
        Magnitude rounding step of the catalogue.
    years : float, optional
        Length of the catalogue in years, to give yearly rates.
    correction : float, default 0.2
        Added to the maximum-curvature Mc (Woessner & Wiemer, 2005).

    Returns
    -------
    FieldReport
        ``.values``: ``b``, ``b_se`` (Shi & Bolt), ``a`` (log10 of the number of
        events >= 0, per year when ``years`` is given), ``mc``, ``n``;
        ``.tables["recurrence"]`` yearly rate and return period of each magnitude.
    """
    m = numbers(magnitudes, "magnitudes", min_n=10)
    dm = positive_number(dm, "dm")
    mc_used = (_mc_maxc(m, dm) + float(correction)) if mc is None else float(mc)
    sel = m[m >= mc_used - 1e-9]
    n = sel.size
    if n < 10:
        raise problem(
            f"Only {n} events are at or above Mc = {fmt(mc_used, 1)}; at least 10 (better 50+) are needed.",
            f"Hanya {n} kejadian pada atau di atas Mc = {fmt(mc_used, 1)}; perlu paling sedikit 10 (lebih baik 50+).",
        )
    mean = float(sel.mean())
    b = np.log10(np.e) / (mean - (mc_used - dm / 2))
    b_se = 2.30 * b**2 * np.sqrt(np.sum((sel - mean) ** 2) / (n * (n - 1)))
    span = positive_number(years, "years") if years is not None else 1.0
    a = float(np.log10(n / span) + b * mc_used)
    mags = np.arange(np.ceil(mc_used * 10) / 10, max(float(m.max()) + 1.0, mc_used + 1.0) + 1e-9, 0.5)
    rate = 10 ** (a - b * mags)
    rec = pd.DataFrame({"magnitude": mags, "rate_at_or_above": rate, "return_period": 1 / rate})
    per = "per year" if years is not None else "in the catalogue"
    per_id = "per tahun" if years is not None else "dalam katalog"

    def draw(ax: Any, **_: Any) -> None:
        mm = np.sort(np.unique(np.round(m / dm) * dm))
        cum = np.array([np.sum(m >= v - 1e-9) for v in mm]) / span
        ax.semilogy(mm, cum, "o", ms=3, label="catalogue")
        g = np.linspace(mc_used, float(m.max()), 50)
        ax.semilogy(g, 10 ** (a - b * g), "-", label=f"b = {fmt(b, 2)}")
        ax.axvline(mc_used, ls=":", color="grey", label="Mc")
        ax.set_xlabel("Magnitude")
        ax.set_ylabel("Number at or above")
        ax.legend()

    lines = [
        line(
            "b = {b} (se {se}) from {n} events at or above Mc = {mc}. Most regions have b near 1: each magnitude step is about 10 times rarer.",
            "b = {b} (se {se}) dari {n} kejadian pada atau di atas Mc = {mc}. Kebanyakan wilayah memiliki b dekat 1: setiap kenaikan satu magnitudo sekitar 10 kali lebih jarang.",
            b=fmt(float(b), 2),
            se=fmt(float(b_se), 2),
            n=n,
            mc=fmt(mc_used, 1),
        ),
        line(
            "a = {a}: about {r} events of magnitude {m0} or more {per_en}.",
            "a = {a}: sekitar {r} kejadian magnitudo {m0} atau lebih {per_id}.",
            a=fmt(a, 2),
            r=fmt(float(10 ** (a - b * (mc_used + 1))), 2),
            m0=fmt(mc_used + 1, 1),
            per_en=per,
            per_id=per_id,
        ),
        line(
            "Extrapolating to magnitudes larger than any in the catalogue is uncertain; say so when you use the recurrence table.",
            "Ekstrapolasi ke magnitudo lebih besar dari yang ada di katalog tidak pasti; sebutkan saat memakai tabel perulangan.",
        ),
    ]
    return make_report(
        ("Gutenberg-Richter b value", "Nilai b Gutenberg-Richter"),
        (
            "Fits the straight line between magnitude and the log of the number of earthquakes, to estimate how often large events happen.",
            "Memasang garis lurus antara magnitudo dan log jumlah gempa, untuk memperkirakan seberapa sering kejadian besar terjadi.",
        ),
        [Section(("Result", "Hasil"), lines, rec)],
        values={
            "b": float(b),
            "b_se": float(b_se),
            "b_se_aki": float(b / np.sqrt(n)),
            "a": a,
            "mc": mc_used,
            "n": n,
        },
        tables={"recurrence": rec},
        plotter=draw,
    )


def omori(times: Any, start: float = 0.0, end: float | None = None) -> FieldReport:
    """Modified Omori law: how fast aftershocks die away, n(t) = K / (t + c)^p.

    Parameters
    ----------
    times : array-like
        Time of each aftershock after the main shock (days, for example).
    start, end : float
        Observation window (default from 0 to the last aftershock).

    Returns
    -------
    FieldReport
        ``.values``: ``K``, ``c``, ``p`` with standard errors (maximum likelihood of
        the non-stationary Poisson process, Ogata 1983) and ``expected_next``: the
        expected number in the next window of the same length.
    """
    t = np.sort(numbers(times, "times", min_n=10, nonnegative=True))
    s = float(start)
    e = float(t.max()) if end is None else float(end)
    t = t[(t >= s) & (t <= e)]
    if t.size < 10 or e <= s:
        raise problem(
            "Need at least 10 aftershocks inside the window.",
            "Perlu paling sedikit 10 gempa susulan di dalam jendela.",
        )

    def integral(k: float, c: float, p: float, a: float, b: float) -> float:
        if abs(p - 1) < 1e-9:
            return float(k * (np.log(b + c) - np.log(a + c)))
        return float(k * ((a + c) ** (1 - p) - (b + c) ** (1 - p)) / (p - 1))

    def nll(theta: np.ndarray) -> float:
        lk, lc, p = theta
        k, c = np.exp(lk), np.exp(lc)
        if not 0.2 < p < 3:
            return np.inf
        return float(-(t.size * np.log(k) - p * np.sum(np.log(t + c)) - integral(k, c, p, s, e)))

    best = None
    for c0 in (0.01, 0.1, 1.0):
        for p0 in (0.9, 1.1, 1.3):
            k0 = t.size / max(integral(1.0, c0, p0, s, e), 1e-12)
            res = optimize.minimize(
                nll,
                np.array([np.log(k0), np.log(c0), p0]),
                method="Nelder-Mead",
                options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 20000},
            )
            if best is None or res.fun < best.fun:
                best = res
    assert best is not None  # noqa: S101
    lk, lc, p = best.x
    k, c = float(np.exp(lk)), float(np.exp(lc))
    from .extremes import _hessian

    try:
        cov = np.linalg.inv(_hessian(nll, best.x))
        se = np.sqrt(np.maximum(np.diag(cov), 0))
        se_k, se_c, se_p = k * se[0], c * se[1], se[2]
    except np.linalg.LinAlgError:  # pragma: no cover
        se_k = se_c = se_p = float("nan")
    nxt = integral(k, c, p, e, e + (e - s))
    lines = [
        line(
            "p = {p} (se {sp}), c = {c}, K = {k}. Typical p values are 0.9 to 1.5; larger p means faster decay.",
            "p = {p} (se {sp}), c = {c}, K = {k}. Nilai p khas 0,9 sampai 1,5; p lebih besar berarti peluruhan lebih cepat.",
            p=fmt(float(p), 2),
            sp=fmt(float(se_p), 2),
            c=fmt(c),
            k=fmt(k),
        ),
        line(
            "If the decay continues, expect about {n} aftershocks in the next {w} time units.",
            "Jika peluruhan berlanjut, perkirakan sekitar {n} gempa susulan dalam {w} satuan waktu berikutnya.",
            n=fmt(nxt, 1),
            w=fmt(e - s),
        ),
    ]

    def draw(ax: Any, **_: Any) -> None:
        edges = np.geomspace(max(t.min(), 1e-3), e, 20)
        counts, _ = np.histogram(t, bins=edges)
        mid = np.sqrt(edges[:-1] * edges[1:])
        ax.loglog(mid, counts / np.diff(edges), "o", label="observed rate")
        ax.loglog(mid, k / (mid + c) ** p, "-", label="Omori fit")
        ax.set_xlabel("Time since main shock")
        ax.set_ylabel("Aftershocks per unit time")
        ax.legend()

    return make_report(
        ("Modified Omori law (aftershock decay)", "Hukum Omori termodifikasi (peluruhan gempa susulan)"),
        (
            "Fits how the rate of aftershocks falls with time after a main shock and forecasts how many are still to come.",
            "Memasang laju gempa susulan yang menurun setelah gempa utama dan meramalkan berapa banyak yang masih akan terjadi.",
        ),
        [Section(("Result", "Hasil"), lines)],
        values={
            "K": k,
            "c": c,
            "p": float(p),
            "K_se": float(se_k),
            "c_se": float(se_c),
            "p_se": float(se_p),
            "expected_next": float(nxt),
            "n": int(t.size),
        },
        plotter=draw,
    )


def recurrence(
    return_period: float | None = None,
    window: float = 50.0,
    probability_target: float | None = None,
) -> FieldReport:
    """Poisson recurrence: chance of at least one event in a time window, P = 1 - exp(-window / T).

    Give ``return_period`` T (years) to get the chance in ``window`` years, or
    ``probability_target`` (for example 0.10 in 50 years) to get the return period
    that design codes mean (475 years for 10% in 50 years).
    """
    w = positive_number(window, "window")
    if (return_period is None) == (probability_target is None):
        raise problem(
            "Give either return_period= or probability_target=.",
            "Berikan return_period= atau probability_target=.",
        )
    if return_period is not None:
        t = positive_number(return_period, "return_period")
        p = float(1 - np.exp(-w / t))
    else:
        p = probability(probability_target, "probability_target")
        t = float(-w / np.log(1 - p))
    tab = pd.DataFrame(
        {"window_years": [1, 10, 25, 50, 100], "chance": [1 - np.exp(-y / t) for y in (1, 10, 25, 50, 100)]}
    )
    return make_report(
        ("Poisson recurrence", "Perulangan Poisson"),
        (
            "Turns a return period into the chance of at least one event during a lifetime, and back.",
            "Mengubah periode ulang menjadi peluang paling sedikit satu kejadian selama masa layan, dan sebaliknya.",
        ),
        [
            Section(
                ("Result", "Hasil"),
                [
                    line(
                        "Return period {t} years: a {pct}% chance of at least one event in {w} years.",
                        "Periode ulang {t} tahun: peluang {pct}% paling sedikit satu kejadian dalam {w} tahun.",
                        t=fmt(t, 0),
                        pct=fmt(100 * p, 1),
                        w=fmt(w, 0),
                    ),
                    line(
                        "A '100-year flood' is not once a century: it has a 1% chance every year and can happen twice in a row.",
                        "'Banjir 100 tahunan' bukan sekali seabad: peluangnya 1% setiap tahun dan bisa terjadi dua tahun berturut-turut.",
                    ),
                ],
                tab,
            )
        ],
        values={"return_period": t, "window": w, "probability": p},
        tables={"by_window": tab},
    )


def psha(
    rate: float,
    b: float,
    m_min: float,
    m_max: float,
    distances: Any,
    gmpe: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    levels: Any = None,
    weights: Any = None,
    n_mag: int = 50,
) -> FieldReport:
    """Basic probabilistic seismic hazard curve for one source zone.

    Parameters
    ----------
    rate : float
        Yearly number of earthquakes of magnitude m_min or more in the zone.
    b : float
        Gutenberg-Richter b value (see :func:`b_value`).
    m_min, m_max : float
        Smallest magnitude that matters and the largest the zone can produce
        (truncated exponential magnitudes).
    distances : array-like
        Distances (km) from the site to possible earthquake locations in the zone,
        each equally likely unless ``weights`` are given.
    gmpe : callable
        Your ground-motion model: ``gmpe(magnitude, distance)`` returns the mean of
        ln(ground motion) and its standard deviation (same shape arrays). Choose a
        published model for your region and units (for example PGA in g).
    levels : array-like, optional
        Ground-motion levels for the curve (default 0.01 to 2, log spaced).

    Returns
    -------
    FieldReport
        ``.tables["hazard_curve"]``: yearly rate and 50-year chance of exceeding each
        level; ``.values["level_475"]`` and ``["level_2475"]``: the ground motion
        with a 10% and 2% chance of being exceeded in 50 years.
    """
    nu = positive_number(rate, "rate")
    bb = positive_number(b, "b")
    if not m_max > m_min:
        raise problem("m_max must be larger than m_min.", "m_max harus lebih besar dari m_min.")
    r = numbers(distances, "distances", positive=True)
    wr = np.full(r.size, 1 / r.size) if weights is None else numbers(weights, "weights", nonnegative=True)
    if wr.size != r.size or wr.sum() <= 0:
        raise problem(
            "weights must have one value per distance.", "weights harus berisi satu nilai per jarak."
        )
    wr = wr / wr.sum()
    beta = bb * np.log(10)
    edges = np.linspace(m_min, m_max, int(n_mag) + 1)
    cdf = (1 - np.exp(-beta * (edges - m_min))) / (1 - np.exp(-beta * (m_max - m_min)))
    pm_ = np.diff(cdf)
    mm = (edges[:-1] + edges[1:]) / 2
    lv = np.geomspace(0.01, 2.0, 40) if levels is None else numbers(levels, "levels", positive=True)
    mgrid, rgrid = np.meshgrid(mm, r, indexing="ij")
    try:
        mu, sig = gmpe(mgrid, rgrid)
    except Exception as exc:
        raise problem(
            "The ground-motion function failed; it must take (magnitude, distance) arrays and return (mean ln, sd).",
            "Fungsi gerakan tanah gagal; harus menerima array (magnitudo, jarak) dan mengembalikan (rata-rata ln, sd).",
        ) from exc
    mu = np.broadcast_to(np.asarray(mu, float), mgrid.shape)
    sig = np.broadcast_to(np.asarray(sig, float), mgrid.shape)
    lam = np.array(
        [
            nu
            * float(
                np.sum(
                    pm_[:, None]
                    * wr[None, :]
                    * (stats.norm.sf((np.log(a) - mu) / sig) if np.all(sig > 0) else (mu > np.log(a)))
                )
            )
            for a in lv
        ]
    )
    p50 = 1 - np.exp(-50 * lam)
    curve = pd.DataFrame(
        {
            "level": lv,
            "yearly_rate": lam,
            "return_period": np.divide(1.0, lam, out=np.full_like(lam, np.inf), where=lam > 0),
            "chance_50_years": p50,
        }
    )

    def level_at(target: float) -> float:
        ok = lam > 0
        if not np.any(ok) or target > lam[ok].max() or target < lam[ok].min():
            return float("nan")
        return float(np.exp(np.interp(np.log(target), np.log(lam[ok][::-1]), np.log(lv[ok][::-1]))))

    l475, l2475 = level_at(1 / 475), level_at(1 / 2475)

    def draw(ax: Any, **_: Any) -> None:
        ax.loglog(lv, lam, "-")
        ax.axhline(1 / 475, ls="--", color="grey", label="10% in 50 years")
        ax.axhline(1 / 2475, ls=":", color="grey", label="2% in 50 years")
        ax.set_xlabel("Ground-motion level")
        ax.set_ylabel("Yearly rate of exceedance")
        ax.legend()

    return make_report(
        ("Probabilistic seismic hazard (one zone)", "Bahaya seismik probabilistik (satu zona)"),
        (
            "Adds up, over all magnitudes and distances, the chance that shaking at the site exceeds each level.",
            "Menjumlahkan, untuk semua magnitudo dan jarak, peluang guncangan di lokasi melebihi setiap tingkat.",
        ),
        [
            Section(
                ("Hazard curve", "Kurva bahaya"),
                [
                    line(
                        "Ground motion with a 10% chance of being exceeded in 50 years (475-year return period): {a}; with 2% (2475 years): {b}.",
                        "Gerakan tanah dengan peluang terlampaui 10% dalam 50 tahun (periode ulang 475 tahun): {a}; dengan 2% (2475 tahun): {b}.",
                        a=fmt(l475),
                        b=fmt(l2475),
                    ),
                    line(
                        "This is a teaching-level calculation for one zone; official hazard maps combine many sources, models and a logic tree.",
                        "Ini perhitungan tingkat pembelajaran untuk satu zona; peta bahaya resmi menggabungkan banyak sumber, model, dan pohon logika.",
                    ),
                ],
                curve.iloc[::5],
            )
        ],
        values={"level_475": l475, "level_2475": l2475},
        tables={"hazard_curve": curve},
        plotter=draw,
    )


def slope_stability(
    cohesion: Any,
    friction_angle: Any,
    unit_weight: Any,
    depth: Any,
    slope_angle: Any,
    water_ratio: Any = 0.0,
    water_unit_weight: float = 9.81,
    n: int = 20000,
    seed: int | None = 1,
) -> FieldReport:
    """Infinite-slope stability with uncertain soil: factor of safety, chance of failure and reliability index.

    FS = (c' + (gamma z cos^2(beta) - u) tan(phi')) / (gamma z sin(beta) cos(beta)), with
    pore pressure u = m gamma_w z cos^2(beta) (m = share of the slice below the water table).

    Parameters
    ----------
    cohesion : number or (mean, sd) or dict
        Effective cohesion c' (kPa).
    friction_angle : number or (mean, sd) or dict
        Effective friction angle phi' (degrees).
    unit_weight : number or (mean, sd)
        Soil unit weight gamma (kN/m3).
    depth : number or (mean, sd)
        Depth z of the slip surface (m).
    slope_angle : number or (mean, sd)
        Slope angle beta (degrees).
    water_ratio : number or (mean, sd), default 0
        m, from 0 (dry) to 1 (water table at the ground surface).
    n, seed
        Latin hypercube sample size and seed.

    Inputs are described as in ``pm.latin_hypercube``.

    Returns
    -------
    FieldReport
        ``.values``: ``fs_mean`` (FS at the mean values), ``p_failure`` (share of
        samples with FS < 1), ``beta`` and ``p_failure_form`` (FORM on FS - 1),
        and FS percentiles.
    """
    from .uncertainty import form, propagate

    def fs(c: Any, phi: Any, gamma: Any, z: Any, beta: Any, m: Any) -> Any:
        b = np.deg2rad(beta)
        u = m * water_unit_weight * z * np.cos(b) ** 2
        return (c + (gamma * z * np.cos(b) ** 2 - u) * np.tan(np.deg2rad(phi))) / (
            gamma * z * np.sin(b) * np.cos(b)
        )

    inputs = {
        "c": cohesion,
        "phi": friction_angle,
        "gamma": unit_weight,
        "z": depth,
        "beta": slope_angle,
        "m": water_ratio,
    }
    prop = propagate(fs, inputs, method="lhs", n=n, seed=seed)
    sample = prop.values["sample"]
    from .uncertainty import _inputs

    dists = _inputs(inputs)
    fs_mean = float(fs(*[np.array([dists[k].mean]) for k in inputs])[0])
    pf = float(np.mean(sample < 1))
    uncertain = any(d.kind != "constant" for d in dists.values())
    if uncertain:
        fr = form(lambda c, phi, gamma, z, beta, m: fs(c, phi, gamma, z, beta, m) - 1, inputs)
        beta_f, pf_f = float(fr.values["beta"]), float(fr.values["p_failure"])
    else:
        beta_f, pf_f = float("nan"), float(fs_mean < 1)
    lines = [
        line(
            "Factor of safety at the mean values = {fs}. 90% of sampled cases fall between {a} and {b}.",
            "Faktor keamanan pada nilai rata-rata = {fs}. 90% kasus sampel berada antara {a} dan {b}.",
            fs=fmt(fs_mean, 2),
            a=fmt(prop.values["p05"], 2),
            b=fmt(prop.values["p95"], 2),
        ),
        line(
            "Chance of failure (FS < 1) = {pf} by sampling; FORM gives beta = {bt} (pf = {pff}).",
            "Peluang gagal (FS < 1) = {pf} dengan sampling; FORM memberi beta = {bt} (pf = {pff}).",
            pf=fmt(pf),
            bt=fmt(beta_f, 2),
            pff=fmt(pf_f),
        ),
        line(
            "Many guidelines ask for FS of at least 1.3 to 1.5 and a failure chance below about 1 in 1000 for slopes near people. The infinite-slope model suits long, shallow slides parallel to the surface.",
            "Banyak pedoman meminta FS paling sedikit 1,3 sampai 1,5 dan peluang gagal di bawah sekitar 1 dari 1000 untuk lereng dekat permukiman. Model lereng tak hingga cocok untuk longsoran panjang dan dangkal sejajar permukaan.",
        ),
    ]
    return make_report(
        ("Probabilistic infinite-slope stability", "Stabilitas lereng tak hingga probabilistik"),
        (
            "Computes the factor of safety of a long slope and, with uncertain soil properties, the chance that it fails.",
            "Menghitung faktor keamanan lereng panjang dan, dengan sifat tanah yang tidak pasti, peluang lereng gagal.",
        ),
        [Section(("Result", "Hasil"), lines, prop.tables["contributions"])],
        values={
            "fs_mean": fs_mean,
            "fs_p05": prop.values["p05"],
            "fs_p50": prop.values["p50"],
            "fs_p95": prop.values["p95"],
            "p_failure": pf,
            "beta": beta_f,
            "p_failure_form": pf_f,
        },
        tables={"contributions": prop.tables["contributions"]},
        plotter=prop.plotter,
    )
