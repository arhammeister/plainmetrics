"""Waiting lines (queueing models) and Little's law (added in 0.5.0).

- :func:`queue` - M/M/1, M/M/c (Erlang C), M/D/1, M/G/1 (Pollaczek-Khinchine)
  and finite-capacity M/M/c/K queues: utilisation, people waiting, waiting
  time, chance of waiting, and the cost of waiting versus servers.
- :func:`littles_law` - L = lambda W: fill in the third number from any two.

Formulas follow Heizer, Render & Munson, *Operations Management* (13th ed.,
2020), Module D, and Gross, Shortle, Thompson & Harris, *Fundamentals of
Queueing Theory* (5th ed., 2018); the tests reproduce Heizer's worked
examples.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from ._msgresult import M
from ._ops_core import OpsReport, Section, check_choice, fmt, ops_report, positive

__all__ = ["queue", "littles_law"]

_MODELS = ("auto", "m/m/c", "m/d/1", "m/g/1", "m/m/c/k")


def _erlang_c(lam: float, mu: float, c: int) -> tuple[float, float]:
    """P0 and the chance an arrival has to wait, for M/M/c."""
    a = lam / mu
    rho = a / c
    terms = sum(a**n / math.factorial(n) for n in range(c))
    last = a**c / (math.factorial(c) * (1 - rho))
    p0 = 1 / (terms + last)
    return p0, last * p0


def _finite(lam: float, mu: float, c: int, k: int) -> tuple[np.ndarray, float]:
    """State probabilities of an M/M/c/K queue (birth-death process) and the effective arrival rate."""
    w = np.empty(k + 1)
    w[0] = 1.0
    for n in range(1, k + 1):
        w[n] = w[n - 1] * lam / (mu * min(n, c))
    p = w / w.sum()
    return p, lam * (1 - p[k])


def queue(
    arrival_rate: float,
    service_rate: float,
    servers: int = 1,
    model: str = "auto",
    capacity: int | None = None,
    service_sd: float | None = None,
    wait_cost: float | None = None,
    server_cost: float | None = None,
) -> OpsReport:
    """Analyse a waiting line in one call.

    Parameters
    ----------
    arrival_rate : float
        Average arrivals per time unit (lambda), for example 2 customers per hour.
    service_rate : float
        Average customers one server can serve per time unit (mu), for example 3 per hour.
    servers : int, default 1
        Number of servers (c).
    model : str, default "auto"
        "m/m/c" (random arrivals and service times), "m/d/1" (fixed service
        time), "m/g/1" (any service time, give ``service_sd``), "m/m/c/k"
        (room for at most ``capacity`` in the system). "auto" picks from the
        other arguments.
    capacity : int, optional
        Maximum number in the system, including those being served.
    service_sd : float, optional
        Standard deviation of the service time, for M/G/1.
    wait_cost, server_cost : float, optional
        Cost per customer per time unit spent waiting in line, and cost per
        server per time unit, to report the total cost.

    Returns
    -------
    OpsReport
        ``values`` has "utilization", "L" and "Lq" (average number in the
        system and in line), "W" and "Wq" (average time in the system and in
        line), "P0" (chance the system is empty) and "P_wait".
        ``tables["probabilities"]`` gives the chance of n customers.

    Notes
    -----
    Heizer et al. (2020), Module D: lambda = 2, mu = 3 gives Lq = 1.33 and
    Wq = 0.667 hours for one server; with 2 servers P0 = 0.5 and Lq = 0.083.
    """
    lam = positive(arrival_rate, "arrival_rate")
    mu = positive(service_rate, "service_rate")
    if isinstance(servers, bool) or not isinstance(servers, (int, np.integer)) or not 1 <= servers <= 1000:
        raise ValueError(f"servers must be a whole number from 1 to 1000; got {servers!r}.")
    c = int(servers)
    kind = check_choice(model, "model", _MODELS)
    if kind == "auto":
        kind = "m/m/c/k" if capacity is not None else ("m/g/1" if service_sd is not None else "m/m/c")
    if kind in ("m/d/1", "m/g/1") and c != 1:
        raise ValueError(f"The {kind.upper()} model has one server; use model='m/m/c' for more.")
    rho = lam / (c * mu)
    probs: pd.DataFrame | None = None
    p_wait: float | None = None
    if kind == "m/m/c/k":
        if (
            capacity is None
            or isinstance(capacity, bool)
            or not isinstance(capacity, (int, np.integer))
            or capacity < c
        ):
            raise ValueError("capacity must be a whole number at least as big as the number of servers.")
        k = int(capacity)
        if k > 100_000:
            raise ValueError("capacity is too large; use model='m/m/c' for an unlimited line.")
        p, lam_eff = _finite(lam, mu, c, k)
        n = np.arange(k + 1)
        L = float(np.dot(n, p))
        Lq = float(np.dot(np.maximum(n - c, 0), p))
        W, Wq = L / lam_eff, Lq / lam_eff
        p0 = float(p[0])
        p_wait = float(p[c:k].sum())
        util = lam_eff / (c * mu)
        probs = pd.DataFrame({"n": n[: min(k + 1, 31)], "probability": p[: min(k + 1, 31)]})
        extra = {"P_full": float(p[k]), "effective_arrival_rate": lam_eff}
    else:
        if rho >= 1:
            raise ValueError(
                f"Arrivals ({lam:g}) come as fast as or faster than the servers can serve ({c} x {mu:g}), so the line grows "
                "without end. Add servers, serve faster, or set capacity=... for a line with limited room."
            )
        util = rho
        extra = {}
        if kind == "m/m/c":
            p0, p_wait = _erlang_c(lam, mu, c)
            Lq = p_wait * rho / (1 - rho)
        else:
            sd = (
                0.0
                if kind == "m/d/1"
                else positive(service_sd if service_sd is not None else -1, "service_sd", allow_zero=True)
            )
            Lq = (lam**2 * sd**2 + rho**2) / (2 * (1 - rho))
            p0 = 1 - rho
            p_wait = rho
        Wq = Lq / lam
        W = Wq + 1 / mu
        L = lam * W
        if kind == "m/m/c":
            nn = np.arange(0, 31)
            a = lam / mu
            pn = np.array(
                [
                    p0 * a**k_ / math.factorial(k_)
                    if k_ <= c
                    else p0 * a**k_ / (math.factorial(c) * c ** (k_ - c))
                    for k_ in nn
                ]
            )
            probs = pd.DataFrame({"n": nn, "probability": pn})
    names = {"m/m/c": f"M/M/{c}", "m/d/1": "M/D/1", "m/g/1": "M/G/1", "m/m/c/k": f"M/M/{c}/{capacity}"}
    label = names[kind]
    lines = [
        M(
            "{model} queue: servers are busy {u}% of the time.",
            "Antrian {model}: server sibuk {u}% dari waktu.",
            model=label,
            u=fmt(100 * util, 1),
        ),
        M(
            "On average {lq} customers wait in line and {l} are in the system; each waits {wq} in line and spends {w} in total (in the time unit of the rates).",
            "Rata-rata {lq} pelanggan menunggu di antrian dan {l} berada di sistem; tiap pelanggan menunggu {wq} di antrian dan {w} secara total (dalam satuan waktu laju).",
            lq=fmt(Lq, 3),
            l=fmt(L, 3),
            wq=fmt(Wq, 4),
            w=fmt(W, 4),
        ),
        M(
            "Chance the system is empty: {p0}%; chance an arrival has to wait: {pw}%.",
            "Peluang sistem kosong: {p0}%; peluang pelanggan yang datang harus menunggu: {pw}%.",
            p0=fmt(100 * p0, 1),
            pw=fmt(100 * (p_wait or 0.0), 1),
        ),
    ]
    if "P_full" in extra:
        lines.append(
            M(
                "The line is full {f}% of the time, so that share of arrivals is turned away.",
                "Antrian penuh {f}% dari waktu, jadi sebanyak itu pelanggan yang datang ditolak.",
                f=fmt(100 * extra["P_full"], 2),
            )
        )
    if util > 0.85:
        lines.append(
            M(
                "Utilisation above 85% makes waits grow fast when arrivals bunch up; one more server or faster service cuts waiting sharply.",
                "Utilisasi di atas 85% membuat waktu tunggu cepat membengkak saat kedatangan menumpuk; tambah satu server atau percepat layanan untuk memangkas antrian.",
            )
        )
    total_cost = None
    if wait_cost is not None or server_cost is not None:
        cw = positive(wait_cost or 0.0, "wait_cost", allow_zero=True)
        cs = positive(server_cost or 0.0, "server_cost", allow_zero=True)
        total_cost = cw * Lq + cs * c
        lines.append(
            M(
                "Cost per time unit: waiting {w} + servers {s} = {t}. Try servers=c+1 to see whether another server pays off.",
                "Biaya per satuan waktu: menunggu {w} + server {s} = {t}. Coba servers=c+1 untuk melihat apakah tambahan server menguntungkan.",
                w=fmt(cw * Lq, 2),
                s=fmt(cs * c, 2),
                t=fmt(total_cost, 2),
            )
        )
    sections = [Section(("Waiting line", "Antrian"), list(lines))]
    if probs is not None:
        sections.append(
            Section(
                ("Chance of n customers in the system", "Peluang ada n pelanggan di sistem"),
                [],
                table=probs.head(11),
                table_id_columns={"probability": "peluang"},
                digits=4,
            )
        )
    values: dict[str, Any] = {
        "model": label,
        "utilization": util,
        "L": L,
        "Lq": Lq,
        "W": W,
        "Wq": Wq,
        "P0": p0,
        "P_wait": p_wait,
        "total_cost": total_cost,
        **extra,
    }
    return ops_report(
        method=("Queueing model", "Model antrian"),
        about=(
            "Predicts how long lines get and how long people wait, from how fast they arrive and how fast they are served.",
            "Memperkirakan panjang antrian dan lama menunggu, dari laju kedatangan dan laju pelayanan.",
        ),
        sections=sections,
        values=values,
        tables={} if probs is None else {"probabilities": probs},
    )


def littles_law(
    L: float | None = None, arrival_rate: float | None = None, W: float | None = None
) -> OpsReport:  # noqa: N803
    """Little's law, L = lambda x W: give any two of the three and get the third.

    Parameters
    ----------
    L : float, optional
        Average number of items in the system (work in process, inventory, people).
    arrival_rate : float, optional
        Average throughput or arrival rate (lambda).
    W : float, optional
        Average time an item spends in the system (flow time).
    """
    given = {"L": L, "arrival_rate": arrival_rate, "W": W}
    missing = [k for k, v in given.items() if v is None]
    if len(missing) != 1:
        raise ValueError("Give exactly two of L, arrival_rate and W; the third is worked out.")
    if L is None:
        lam_, w_ = positive(arrival_rate, "arrival_rate"), positive(W, "W")
        L_ = lam_ * w_
    elif arrival_rate is None:
        L_, w_ = positive(L, "L"), positive(W, "W")
        lam_ = L_ / w_
    else:
        L_, lam_ = positive(L, "L"), positive(arrival_rate, "arrival_rate")
        w_ = L_ / lam_
    line = M(
        "In the system on average: {L} items; throughput {lam} per time unit; time in the system {w}.",
        "Rata-rata di sistem: {L} unit; throughput {lam} per satuan waktu; waktu di sistem {w}.",
        L=fmt(L_, 3),
        lam=fmt(lam_, 3),
        w=fmt(w_, 3),
    )
    return ops_report(
        method=("Little's law", "Hukum Little"),
        about=(
            "Links how many items are in a process, how fast they flow through and how long each stays.",
            "Menghubungkan jumlah barang dalam proses, seberapa cepat barang mengalir dan berapa lama tiap barang tinggal.",
        ),
        sections=[Section(("Little's law", "Hukum Little"), [line])],
        values={"L": L_, "arrival_rate": lam_, "W": w_},
    )
