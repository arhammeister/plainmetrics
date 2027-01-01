"""Operations management tools (added in 0.5.0).

- :func:`break_even` - break-even point in units and money.
- :func:`capacity` - utilisation and efficiency.
- :func:`decision_table` - choosing under uncertainty: maximax, maximin, Hurwicz,
  Laplace, minimax regret, expected monetary value and the value of perfect information.
- :func:`schedule_jobs` - job sequencing by FCFS, SPT, LPT, EDD and critical ratio.
- :func:`johnson_rule` - two-machine flow shop sequencing (Johnson, 1954).
- :func:`line_balancing` - assembly line balancing to a cycle time.
- :func:`learning_curve` - time for the n-th unit and for the first n units.
- :func:`oee` - overall equipment effectiveness.
- :func:`fmea` - failure mode and effects analysis (risk priority numbers).
- :func:`center_of_gravity` - facility location by the centre of gravity.
- :func:`time_study` - normal and standard time from a stopwatch time study.
- :func:`work_sampling_size` - observations needed in a work sampling study.
- :func:`overbooking` - how many reservations to accept beyond capacity.
- :func:`servqual` - SERVQUAL gaps between perceived and expected service.

Formulas follow Heizer, Render & Munson, *Operations Management* (13th ed.,
2020), and Stevenson, *Operations Management* (14th ed., 2021); the tests
reproduce the textbooks' worked examples.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ._bilingual import add_labels
from ._msgresult import M
from ._ops_core import (
    OpsReport,
    Section,
    check_choice,
    fmt,
    labels,
    numbers,
    ops_check,
    ops_report,
    positive,
    probability,
)
from ._result import Result

__all__ = [
    "break_even",
    "capacity",
    "decision_table",
    "schedule_jobs",
    "johnson_rule",
    "line_balancing",
    "learning_curve",
    "oee",
    "fmea",
    "center_of_gravity",
    "time_study",
    "work_sampling_size",
    "overbooking",
    "servqual",
]

add_labels({"largest gap": "kesenjangan terbesar"})


def break_even(
    fixed_cost: float, price: float, variable_cost: float, volume: float | None = None
) -> OpsReport:
    """Break-even analysis: the volume at which revenue covers all costs.

    Notes
    -----
    BEP (units) = F / (P - V); BEP (money) = F / (1 - V / P); profit at volume
    x is (P - V) x - F (Heizer et al., 2020, Supplement 7: F = 10,000,
    P = 15, V = 5 gives 1,000 units).
    """
    F = positive(fixed_cost, "fixed_cost", allow_zero=True)
    P = positive(price, "price")
    V = positive(variable_cost, "variable_cost", allow_zero=True)
    if V >= P:
        raise ValueError("price must be higher than variable_cost, or every unit sold loses money.")
    units = F / (P - V)
    money = F / (1 - V / P)
    lines = [
        M(
            "Break even at {u} units ({m} in sales). Each unit adds {c} towards fixed costs and profit.",
            "Titik impas pada {u} unit ({m} penjualan). Setiap unit menyumbang {c} untuk biaya tetap dan laba.",
            u=fmt(units, 1),
            m=fmt(money, 2),
            c=fmt(P - V, 2),
        )
    ]
    profit = None
    if volume is not None:
        x = positive(volume, "volume", allow_zero=True)
        profit = (P - V) * x - F
        lines.append(
            M(
                "At {x} units the {pl} is {p}.",
                "Pada {x} unit, {pl} sebesar {p}.",
                x=fmt(x, 1),
                pl=M("profit", "laba") if profit >= 0 else M("loss", "rugi"),
                p=fmt(abs(profit), 2),
            )
        )
    return ops_report(
        method=("Break-even analysis", "Analisis titik impas"),
        about=(
            "The sales volume at which a product stops losing money.",
            "Volume penjualan saat produk berhenti merugi.",
        ),
        sections=[Section(("Break-even point", "Titik impas"), list(lines))],
        values={"units": units, "sales": money, "contribution": P - V, "profit": profit},
    )


def capacity(design: float, effective: float, actual: float) -> OpsReport:
    """Utilisation (actual / design capacity) and efficiency (actual / effective capacity).

    Heizer et al. (2020), Supplement 7: design 1,200, effective 1,050, actual 960
    gives 80% utilisation and 91.4% efficiency.
    """
    d = positive(design, "design")
    e = positive(effective, "effective")
    a = positive(actual, "actual", allow_zero=True)
    if e > d:
        raise ValueError("effective capacity cannot be above design capacity.")
    u, ef = a / d, a / e
    lines = [
        M(
            "Utilisation {u}% of design capacity; efficiency {e}% of effective capacity.",
            "Utilisasi {u}% dari kapasitas desain; efisiensi {e}% dari kapasitas efektif.",
            u=fmt(100 * u, 1),
            e=fmt(100 * ef, 1),
        )
    ]
    return ops_report(
        method=("Capacity utilisation and efficiency", "Utilisasi dan efisiensi kapasitas"),
        about=(
            "How much of the available capacity is really used.",
            "Seberapa banyak kapasitas yang tersedia benar-benar dipakai.",
        ),
        sections=[Section(("Capacity", "Kapasitas"), list(lines))],
        values={"utilization": u, "efficiency": ef},
    )


def decision_table(
    payoffs: Any,
    probabilities: Sequence[float] | None = None,
    alternatives: Sequence[Any] | None = None,
    states: Sequence[Any] | None = None,
    hurwicz: float = 0.5,
    costs: bool = False,
) -> OpsReport:
    """Decision making under uncertainty and risk from a payoff table.

    Parameters
    ----------
    payoffs : 2-D list or DataFrame
        One row per alternative, one column per state of nature (for example
        favourable and unfavourable market).
    probabilities : list, optional
        Chance of each state. Gives EMV, EV with perfect information and EVPI.
    hurwicz : float, default 0.5
        Coefficient of realism (weight on the best outcome) for the Hurwicz criterion.
    costs : bool, default False
        True if the table holds costs (lower is better).

    Notes
    -----
    Heizer et al. (2020), Module A, Getz Products: payoffs [[200000, -180000],
    [100000, -20000], [0, 0]] with probabilities 0.5 give EMV 10,000, 40,000
    and 0, and EVPI = 60,000.
    """
    if isinstance(payoffs, pd.DataFrame):
        alternatives = list(payoffs.index) if alternatives is None else alternatives
        states = list(payoffs.columns) if states is None else states
        payoffs = payoffs.to_numpy()
    X = np.asarray(payoffs, dtype=float)
    if X.ndim != 2 or X.shape[0] < 2 or not np.all(np.isfinite(X)):
        raise ValueError("payoffs must be a table of numbers with at least 2 alternatives (rows).")
    sign = -1.0 if costs else 1.0
    Y = sign * X
    alt = labels(X.shape[0], alternatives, "alternatives")
    sts = labels(X.shape[1], states, "states")
    a = probability(hurwicz, "hurwicz", open_interval=False)
    regret = Y.max(axis=0) - Y
    crit: dict[str, np.ndarray] = {
        "maximax": Y.max(axis=1),
        "maximin": Y.min(axis=1),
        "hurwicz": a * Y.max(axis=1) + (1 - a) * Y.min(axis=1),
        "laplace": Y.mean(axis=1),
        "minimax_regret": -regret.max(axis=1),
    }
    names = {
        "maximax": ("Maximax (optimistic)", "Maksimaks (optimis)"),
        "maximin": ("Maximin (pessimistic)", "Maksimin (pesimis)"),
        "hurwicz": ("Hurwicz (realism)", "Hurwicz (realistis)"),
        "laplace": ("Laplace (equally likely)", "Laplace (peluang sama)"),
        "minimax_regret": ("Minimax regret", "Minimaks penyesalan"),
        "emv": ("Expected monetary value (EMV)", "Nilai uang harapan (EMV)"),
    }
    evpi = evwpi = None
    if probabilities is not None:
        p = numbers(probabilities, "probabilities", nonnegative=True)
        if p.size != X.shape[1] or not np.isclose(p.sum(), 1):
            raise ValueError(f"probabilities must be {X.shape[1]} numbers that add up to 1.")
        crit["emv"] = Y @ p
        evwpi_y = float(Y.max(axis=0) @ p)
        evpi = evwpi_y - float(crit["emv"].max())
        evwpi = sign * evwpi_y
    tab = pd.DataFrame(X, index=alt, columns=sts)
    for k, v in crit.items():
        tab[k] = sign * v if k != "minimax_regret" else -v
    best = {k: alt[int(np.argmax(v))] for k, v in crit.items()}
    rows = [{"criterion": names[k][0], "best": best[k], "value": float(tab[k].loc[best[k]])} for k in crit]
    summary = pd.DataFrame(rows)
    lines = [M("{c}: {b}.", "{c}: {b}.", c=M(*names[k]), b=best[k]) for k in crit]
    if evpi is not None:
        lines.append(
            M(
                "Perfect information about which state will happen would be worth at most {v} (EVPI); never pay more for a study or survey.",
                "Informasi sempurna tentang keadaan yang akan terjadi bernilai paling banyak {v} (EVPI); jangan pernah membayar lebih untuk studi atau survei.",
                v=fmt(evpi, 2),
            )
        )
    lines.append(
        M(
            "With probabilities, EMV is the usual choice; without them, pick the criterion that matches your attitude to risk.",
            "Bila ada peluang, EMV adalah pilihan yang lazim; tanpa peluang, pilih kriteria yang sesuai sikap Anda terhadap risiko.",
        )
    )
    return ops_report(
        method=("Decision table", "Tabel keputusan"),
        about=(
            "Compares alternatives whose results depend on an uncertain future, by several decision rules.",
            "Membandingkan alternatif yang hasilnya bergantung pada masa depan yang tidak pasti, dengan beberapa aturan keputusan.",
        ),
        sections=[
            Section(
                ("Best alternative by each rule", "Alternatif terbaik menurut setiap aturan"),
                list(lines),
                table=summary,
                table_id_columns={"criterion": "kriteria", "best": "terbaik", "value": "nilai"},
                digits=2,
            ),
            Section(("Payoff table", "Tabel hasil"), [], table=tab, digits=2),
        ],
        values={
            "best": best,
            "evpi": evpi,
            "ev_perfect_information": evwpi,
            "emv": None if "emv" not in crit else dict(zip(alt, (sign * crit["emv"]).tolist(), strict=True)),
        },
        tables={"summary": summary, "table": tab, "regret": pd.DataFrame(regret, index=alt, columns=sts)},
    )


def _schedule_metrics(order: list[int], p: np.ndarray, due: np.ndarray | None) -> dict[str, float]:
    t = np.cumsum(p[order])
    flow = float(t.sum())
    out = {
        "total_flow_time": flow,
        "average_completion_time": flow / len(order),
        "utilization": float(p.sum() / flow),
        "average_jobs_in_system": flow / float(p.sum()),
        "makespan": float(t[-1]),
    }
    if due is not None:
        late = np.maximum(t - due[order], 0)
        out.update(
            {
                "average_lateness": float(late.mean()),
                "late_jobs": float((late > 0).sum()),
                "max_lateness": float(late.max()),
            }
        )
    return out


def schedule_jobs(
    times: Sequence[float] | Mapping[str, float],
    due: Sequence[float] | None = None,
    jobs: Sequence[Any] | None = None,
    rule: str = "all",
    today: float = 0.0,
) -> OpsReport:
    """Sequence jobs on one work centre by priority rules and compare them.

    Parameters
    ----------
    times : list or dict
        Processing time of each job (in the order the jobs arrived).
    due : list, optional
        Due date of each job (days from now, or a day number with ``today``).
    rule : str, default "all"
        "fcfs" (first come, first served), "spt" (shortest processing time),
        "lpt" (longest), "edd" (earliest due date), "cr" (critical ratio:
        (due - today) / time, smallest first) or "all".

    Notes
    -----
    Utilisation = total processing time / total flow time; average jobs in the
    system = total flow time / total processing time (Heizer et al., 2020,
    ch. 15; their Example 4 gives SPT an average completion time of 13 days).
    """
    if isinstance(times, Mapping):
        jobs = list(times.keys())
        times = list(times.values())
    p = numbers(times, "times", strictly_positive=True)
    nm = labels(p.size, jobs, "jobs")
    d = None if due is None else numbers(due, "due")
    if d is not None and d.size != p.size:
        raise ValueError("due must have one date per job.")
    rules = ["fcfs", "spt", "lpt"] + (["edd", "cr"] if d is not None else [])
    chosen = check_choice(rule, "rule", ["all", *rules])
    use = rules if chosen == "all" else [chosen]
    idx = np.arange(p.size)
    orders = {
        "fcfs": list(idx),
        "spt": list(np.lexsort((idx, p))),
        "lpt": list(np.lexsort((idx, -p))),
    }
    if d is not None:
        orders["edd"] = list(np.lexsort((idx, d)))
        orders["cr"] = list(np.lexsort((idx, (d - float(today)) / p)))
    rows = []
    for r in use:
        met = _schedule_metrics(orders[r], p, None if d is None else d - float(today))
        rows.append({"rule": r.upper(), "sequence": " ".join(nm[i] for i in orders[r]), **met})
    tab = pd.DataFrame(rows)
    best_flow = tab.loc[tab["average_completion_time"].idxmin(), "rule"]
    lines = [
        M(
            "Shortest average completion time: {r}. SPT always minimises average flow time and jobs waiting.",
            "Rata-rata waktu penyelesaian terpendek: {r}. SPT selalu meminimalkan rata-rata waktu alir dan jumlah pekerjaan menunggu.",
            r=best_flow,
        )
    ]
    if d is not None:
        best_late = tab.loc[tab["average_lateness"].idxmin(), "rule"]
        lines.append(
            M(
                "Least average lateness: {r}. EDD minimises the largest lateness, so it suits customers with firm due dates.",
                "Rata-rata keterlambatan terkecil: {r}. EDD meminimalkan keterlambatan terbesar, sehingga cocok untuk pelanggan dengan tenggat tegas.",
                r=best_late,
            )
        )
    return ops_report(
        method=("Job sequencing rules", "Aturan pengurutan pekerjaan"),
        about=(
            "Compares the order in which to work on jobs, by speed, utilisation and lateness.",
            "Membandingkan urutan pengerjaan pekerjaan, menurut kecepatan, utilisasi dan keterlambatan.",
        ),
        sections=[
            Section(
                ("Sequences compared", "Perbandingan urutan"),
                list(lines),
                table=tab,
                table_id_columns={"rule": "aturan", "sequence": "urutan"},
                digits=2,
            )
        ],
        values={
            "best_flow_rule": str(best_flow),
            "sequences": dict(zip(tab["rule"], tab["sequence"], strict=True)),
        },
        tables={"rules": tab},
    )


def johnson_rule(
    machine1: Sequence[float], machine2: Sequence[float], jobs: Sequence[Any] | None = None
) -> OpsReport:
    """Johnson's rule: the order of jobs through two machines in series that finishes all jobs soonest.

    Heizer et al. (2020), ch. 15, Example 7: times (5, 2), (3, 6), (8, 4),
    (10, 7), (7, 12) give the sequence B E D C A and a makespan of 35.
    """
    a = numbers(machine1, "machine1", nonnegative=True)
    b = numbers(machine2, "machine2", nonnegative=True)
    if a.size != b.size or a.size < 2:
        raise ValueError("machine1 and machine2 must give a time for each of at least 2 jobs.")
    nm = labels(a.size, jobs, "jobs")
    front = sorted((i for i in range(a.size) if a[i] < b[i]), key=lambda i: (a[i], i))
    back = sorted((i for i in range(a.size) if a[i] >= b[i]), key=lambda i: (-b[i], i))
    order = front + back
    t1 = t2 = 0.0
    rows: list[dict[str, Any]] = []
    for i in order:
        t1 += a[i]
        start2 = max(t1, t2)
        t2 = start2 + b[i]
        rows.append(
            {
                "job": nm[i],
                "machine1_end": t1,
                "machine2_start": start2,
                "machine2_end": t2,
                "machine2_idle_before": start2 - (rows[-1]["machine2_end"] if rows else 0.0),
            }
        )
    tab = pd.DataFrame(rows)
    lines = [
        M(
            "Best sequence: {s}. All jobs are finished after {m}.",
            "Urutan terbaik: {s}. Semua pekerjaan selesai setelah {m}.",
            s=" ".join(nm[i] for i in order),
            m=fmt(t2, 2),
        )
    ]
    return ops_report(
        method=("Johnson's rule (two machines)", "Aturan Johnson (dua mesin)"),
        about=(
            "Orders jobs that go through two machines in the same order, so the last job finishes as early as possible.",
            "Mengurutkan pekerjaan yang melewati dua mesin dengan urutan sama, agar pekerjaan terakhir selesai secepat mungkin.",
        ),
        sections=[Section(("Sequence", "Urutan"), list(lines), table=tab, digits=2)],
        values={"sequence": [nm[i] for i in order], "makespan": t2},
        tables={"schedule": tab},
    )


def line_balancing(
    tasks: Mapping[str, tuple[float, Sequence[str]]],
    cycle_time: float | None = None,
    available_time: float | None = None,
    demand: float | None = None,
    rule: str = "most_followers",
) -> OpsReport:
    """Assembly line balancing: group tasks into as few work stations as the cycle time allows.

    Parameters
    ----------
    tasks : dict
        ``{task: (time, [predecessors])}``, for example
        ``{"A": (10, []), "B": (11, ["A"]), ...}``.
    cycle_time : float, optional
        Maximum time per station. Or give ``available_time`` and ``demand``:
        cycle time = available time / demand.
    rule : {"most_followers", "longest_time"}
        Which ready task to assign first; ties go to the other rule, then the name.

    Notes
    -----
    Theoretical minimum stations = ceil(sum of times / cycle time); efficiency =
    sum of times / (stations x cycle time) (Heizer et al., 2020, ch. 9,
    Example 8: 66 minutes of work at a 12-minute cycle needs 6 stations, 91.7%
    efficient).
    """
    if not isinstance(tasks, Mapping) or len(tasks) < 2:
        raise ValueError("tasks must be a dict like {'A': (10, []), 'B': (11, ['A'])} with at least 2 tasks.")
    t: dict[str, float] = {}
    pred: dict[str, list[str]] = {}
    for k, v in tasks.items():
        if not isinstance(v, (tuple, list)) or len(v) != 2:
            raise ValueError(f"Task {k!r} must be (time, [predecessors]).")
        t[str(k)] = positive(v[0], f"time of {k}")
        pred[str(k)] = [str(x) for x in v[1]]
    for k, ps in pred.items():
        for x in ps:
            if x not in t:
                raise ValueError(f"Task {k!r} depends on {x!r}, which is not in the list.")
    if cycle_time is None:
        if available_time is None or demand is None:
            raise ValueError("Give cycle_time=..., or available_time=... and demand=...")
        C = positive(available_time, "available_time") / positive(demand, "demand")
    else:
        C = positive(cycle_time, "cycle_time")
    if max(t.values()) > C + 1e-9:
        raise ValueError(
            f"A task takes longer ({max(t.values()):g}) than the cycle time ({C:g}); split it or lengthen the cycle."
        )
    how = check_choice(rule, "rule", ("most_followers", "longest_time"))
    succ: dict[str, set[str]] = {k: set() for k in t}
    for k, ps in pred.items():
        for x in ps:
            succ[x].add(k)

    def followers(k: str, seen: set[str] | None = None) -> set[str]:
        out: set[str] = set()
        stack = list(succ[k])
        while stack:
            x = stack.pop()
            if x not in out:
                out.add(x)
                stack.extend(succ[x])
        return out

    nfol = {k: len(followers(k)) for k in t}
    # Detect cycles in the precedence graph.
    if any(k in followers(k) for k in t):
        raise ValueError("The predecessors form a loop; check the task list.")
    done: set[str] = set()
    stations: list[list[str]] = []
    while len(done) < len(t):
        left = C
        cur: list[str] = []
        while True:
            ready = [
                k for k in t if k not in done and all(p in done for p in pred[k]) and t[k] <= left + 1e-9
            ]
            if not ready:
                break
            key = (
                (lambda k: (-nfol[k], -t[k], k))
                if how == "most_followers"
                else (lambda k: (-t[k], -nfol[k], k))
            )
            k = min(ready, key=key)
            cur.append(k)
            done.add(k)
            left -= t[k]
        stations.append(cur)
    total = sum(t.values())
    n = len(stations)
    eff = total / (n * C)
    theo = int(np.ceil(total / C - 1e-9))
    tab = pd.DataFrame(
        [
            {
                "station": i + 1,
                "tasks": ", ".join(s),
                "time": sum(t[k] for k in s),
                "idle": C - sum(t[k] for k in s),
            }
            for i, s in enumerate(stations)
        ]
    )
    lines = [
        M(
            "Cycle time {c}: {n} stations (theoretical minimum {m}); efficiency {e}%, idle time {i} per cycle.",
            "Waktu siklus {c}: {n} stasiun (minimum teoretis {m}); efisiensi {e}%, waktu menganggur {i} per siklus.",
            c=fmt(C, 2),
            n=n,
            m=theo,
            e=fmt(100 * eff, 1),
            i=fmt(n * C - total, 2),
        ),
        M(
            "Balance delay {d}%. To improve, try the other rule, split long tasks or change the cycle time.",
            "Balance delay {d}%. Untuk memperbaiki, coba aturan lain, pecah tugas yang panjang atau ubah waktu siklus.",
            d=fmt(100 * (1 - eff), 1),
        ),
    ]
    return ops_report(
        method=("Assembly line balancing", "Penyeimbangan lintasan perakitan"),
        about=(
            "Groups tasks into work stations so each station's work fits within the cycle time, using as few stations as possible.",
            "Mengelompokkan tugas ke stasiun kerja agar pekerjaan tiap stasiun muat dalam waktu siklus, dengan stasiun sesedikit mungkin.",
        ),
        sections=[
            Section(
                ("Stations", "Stasiun"),
                list(lines),
                table=tab,
                table_id_columns={
                    "station": "stasiun",
                    "tasks": "tugas",
                    "time": "waktu",
                    "idle": "menganggur",
                },
                digits=2,
            )
        ],
        values={
            "cycle_time": C,
            "stations": n,
            "theoretical_minimum": theo,
            "efficiency": eff,
            "assignment": [list(s) for s in stations],
        },
        tables={"stations": tab},
    )


def learning_curve(first_unit_time: float, rate: float, units: int | Sequence[int] = 8) -> OpsReport:
    """Learning curve: each time output doubles, the time per unit falls to ``rate`` of what it was.

    Notes
    -----
    T_N = T_1 x N^b with b = ln(rate) / ln 2 (Heizer et al., 2020, Supplement 10:
    T_1 = 100,000 hours at 80% gives 51,200 hours for unit 8).
    """
    T1 = positive(first_unit_time, "first_unit_time")
    r = probability(rate, "rate")
    b = float(np.log(r) / np.log(2))
    ns = [int(units)] if np.isscalar(units) else [int(u) for u in units]
    if any(n < 1 for n in ns) or max(ns) > 10_000_000:
        raise ValueError("units must be whole numbers from 1 to 10,000,000.")
    top = max(ns)
    k = np.arange(1, top + 1)
    each = T1 * k**b
    cum = np.cumsum(each)
    tab = pd.DataFrame(
        {
            "unit": ns,
            "unit_time": [each[n - 1] for n in ns],
            "cumulative_time": [cum[n - 1] for n in ns],
            "average_time": [cum[n - 1] / n for n in ns],
        }
    )
    lines = [
        M(
            "Unit {n} takes {t}; the first {n} units take {c} in total (average {a}).",
            "Unit ke-{n} butuh {t}; {n} unit pertama butuh total {c} (rata-rata {a}).",
            n=top,
            t=fmt(float(each[-1]), 2),
            c=fmt(float(cum[-1]), 2),
            a=fmt(float(cum[-1] / top), 2),
        ),
        M(
            "Learning exponent b = {b}. Use this to plan staffing, cost and delivery for the first batches.",
            "Eksponen belajar b = {b}. Gunakan untuk merencanakan tenaga kerja, biaya dan pengiriman batch-batch awal.",
            b=fmt(b, 4),
        ),
    ]
    return ops_report(
        method=("Learning curve", "Kurva belajar"),
        about=(
            "How the time per unit falls as workers gain experience.",
            "Bagaimana waktu per unit turun seiring pengalaman pekerja.",
        ),
        sections=[
            Section(
                ("Learning curve", "Kurva belajar"),
                list(lines),
                table=tab,
                table_id_columns={
                    "unit_time": "waktu_unit",
                    "cumulative_time": "waktu_kumulatif",
                    "average_time": "waktu_rata_rata",
                },
                digits=2,
            )
        ],
        values={"b": b, "unit_time": float(each[-1]), "cumulative_time": float(cum[-1])},
        tables={"learning": tab},
    )


def oee(
    planned_time: float,
    downtime: float,
    ideal_cycle_time: float,
    total_count: float,
    good_count: float,
) -> OpsReport:
    """Overall equipment effectiveness: availability x performance x quality.

    Parameters
    ----------
    planned_time : float
        Planned production time (minutes).
    downtime : float
        Stops during that time (breakdowns, setups), same unit.
    ideal_cycle_time : float
        Fastest possible time per piece, same unit.
    total_count, good_count : float
        Pieces made, and pieces good the first time.

    Notes
    -----
    Availability = run time / planned time; performance = ideal cycle time x
    total count / run time; quality = good / total (Nakajima, 1988). 85% is
    often called world class.
    """
    P = positive(planned_time, "planned_time")
    D = positive(downtime, "downtime", allow_zero=True)
    ict = positive(ideal_cycle_time, "ideal_cycle_time")
    tot = positive(total_count, "total_count")
    good = positive(good_count, "good_count", allow_zero=True)
    if D >= P:
        raise ValueError("downtime must be less than planned_time.")
    if good > tot:
        raise ValueError("good_count cannot be more than total_count.")
    run = P - D
    av, pe, qu = run / P, ict * tot / run, good / tot
    if pe > 1 + 1e-9:
        raise ValueError(
            "Performance comes out above 100%: check ideal_cycle_time (it may be too long) or the counts."
        )
    o = av * pe * qu
    losses = {"availability": 1 - av, "performance": 1 - pe, "quality": 1 - qu}
    worst = max(losses, key=lambda k: losses[k])
    tab = pd.DataFrame(
        {"factor": ["availability", "performance", "quality", "OEE"], "value": [av, pe, qu, o]}
    )
    worst_txt = {
        "availability": ("availability (stops and setups)", "ketersediaan (berhenti dan setup)"),
        "performance": (
            "performance (slow cycles and small stops)",
            "performa (siklus lambat dan berhenti sebentar)",
        ),
        "quality": ("quality (scrap and rework)", "kualitas (scrap dan pengerjaan ulang)"),
    }
    lines = [
        M(
            "OEE = {a}% x {p}% x {q}% = {o}% ({world} the 85% world-class level).",
            "OEE = {a}% x {p}% x {q}% = {o}% ({world} tingkat kelas dunia 85%).",
            a=fmt(100 * av, 1),
            p=fmt(100 * pe, 1),
            q=fmt(100 * qu, 1),
            o=fmt(100 * o, 1),
            world=M("at or above", "di atas atau sama dengan") if o >= 0.85 else M("below", "di bawah"),
        ),
        M(
            "The biggest loss is in {w}: start there.",
            "Kerugian terbesar ada pada {w}: mulai dari sana.",
            w=M(*worst_txt[worst]),
        ),
    ]
    return ops_report(
        method=("Overall equipment effectiveness (OEE)", "Overall equipment effectiveness (OEE)"),
        about=(
            "One number for how well a machine is used: running when planned, at full speed, making good parts.",
            "Satu angka untuk seberapa baik mesin dipakai: berjalan sesuai rencana, dengan kecepatan penuh, menghasilkan produk baik.",
        ),
        sections=[
            Section(
                ("OEE", "OEE"),
                list(lines),
                table=tab,
                table_id_columns={"factor": "faktor", "value": "nilai"},
                digits=4,
            )
        ],
        values={"oee": o, "availability": av, "performance": pe, "quality": qu, "biggest_loss": worst},
        tables={"oee": tab},
    )


def fmea(
    data: pd.DataFrame, mode: str, severity: str, occurrence: str, detection: str, action_at: float = 100
) -> OpsReport:
    """Failure mode and effects analysis: rank failure modes by risk priority number (RPN).

    Parameters
    ----------
    data : DataFrame
        One row per failure mode.
    mode, severity, occurrence, detection : str
        Column names. Ratings are 1 to 10 (detection: 10 = almost impossible to detect).
    action_at : float, default 100
        RPN at or above which action is recommended. Any severity of 9 or 10
        is flagged too, whatever its RPN (AIAG-VDA FMEA handbook, 2019).
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a DataFrame with one row per failure mode.")
    for c in (mode, severity, occurrence, detection):
        if c not in data.columns:
            raise KeyError(f"No column called {c!r}.")
    sev = numbers(data[severity], "severity")
    occ = numbers(data[occurrence], "occurrence")
    det = numbers(data[detection], "detection")
    for arr, nm in ((sev, "severity"), (occ, "occurrence"), (det, "detection")):
        if (arr < 1).any() or (arr > 10).any():
            raise ValueError(f"{nm} ratings must be from 1 to 10.")
    tab = pd.DataFrame({"mode": data[mode].astype(str).to_numpy(), "S": sev, "O": occ, "D": det})
    tab["RPN"] = tab["S"] * tab["O"] * tab["D"]
    tab["action"] = (tab["RPN"] >= action_at) | (tab["S"] >= 9)
    tab = tab.sort_values(["RPN", "S"], ascending=False).reset_index(drop=True)
    flagged = tab[tab["action"]]
    lines = [
        M(
            "{k} of {n} failure modes need action (RPN {a} or more, or severity 9-10). Highest: {top} (RPN {r}).",
            "{k} dari {n} mode kegagalan perlu tindakan (RPN {a} atau lebih, atau keparahan 9-10). Tertinggi: {top} (RPN {r}).",
            k=len(flagged),
            n=len(tab),
            a=fmt(action_at, 0),
            top=str(tab["mode"].iloc[0]),
            r=fmt(float(tab["RPN"].iloc[0]), 0),
        ),
        M(
            "Lower occurrence (fix the cause) before detection (more inspection); severity only falls with a design change.",
            "Turunkan kejadian (perbaiki penyebab) sebelum deteksi (inspeksi lebih banyak); keparahan hanya turun dengan perubahan desain.",
        ),
    ]
    return ops_report(
        method=("Failure mode and effects analysis (FMEA)", "Failure mode and effects analysis (FMEA)"),
        about=(
            "Ranks what could go wrong by how bad, how often and how hard to catch it is.",
            "Mengurutkan apa yang bisa salah menurut seberapa parah, seberapa sering dan seberapa sulit terdeteksi.",
        ),
        sections=[
            Section(
                ("Risk priority", "Prioritas risiko"),
                list(lines),
                table=tab,
                table_id_columns={"mode": "mode", "action": "tindakan"},
                digits=0,
            )
        ],
        values={"top": str(tab["mode"].iloc[0]), "flagged": flagged["mode"].tolist()},
        tables={"fmea": tab},
    )


def center_of_gravity(
    x: Sequence[float], y: Sequence[float], volume: Sequence[float], names: Sequence[Any] | None = None
) -> OpsReport:
    """Centre-of-gravity location for a warehouse or plant serving several places.

    x = sum(x_i Q_i) / sum(Q_i), y likewise (Heizer et al., 2020, ch. 8).
    """
    xs = numbers(x, "x", min_size=2)
    ys = numbers(y, "y", min_size=2)
    q = numbers(volume, "volume", nonnegative=True, min_size=2)
    if not xs.size == ys.size == q.size or q.sum() == 0:
        raise ValueError("x, y and volume must have one value per place, and volumes cannot all be 0.")
    cx, cy = float(xs @ q / q.sum()), float(ys @ q / q.sum())
    nm = labels(xs.size, names, "names")
    lines = [
        M("Best spot: x = {x}, y = {y}.", "Lokasi terbaik: x = {x}, y = {y}.", x=fmt(cx, 3), y=fmt(cy, 3)),
        M(
            "Check roads, land and costs near this point before deciding.",
            "Periksa jalan, lahan dan biaya di sekitar titik ini sebelum memutuskan.",
        ),
    ]
    return ops_report(
        method=("Centre-of-gravity method", "Metode pusat gravitasi"),
        about=(
            "A starting location that keeps shipping distance times volume low.",
            "Lokasi awal yang membuat jarak kali volume pengiriman tetap rendah.",
        ),
        sections=[
            Section(
                ("Location", "Lokasi"),
                list(lines),
                table=pd.DataFrame({"place": nm, "x": xs, "y": ys, "volume": q}),
                digits=2,
            )
        ],
        values={"x": cx, "y": cy},
    )


def time_study(
    observed_times: Any, rating: float = 1.0, allowance: float = 0.15, allowance_on: str = "job"
) -> OpsReport:
    """Stopwatch time study: normal time and standard time.

    Parameters
    ----------
    observed_times : list
        Observed times for one work element.
    rating : float, default 1.0
        Performance rating (1.1 = the worker was 10% faster than normal).
    allowance : float, default 0.15
        Personal, fatigue and delay allowance as a share.
    allowance_on : {"job", "time"}
        "job": standard = normal / (1 - allowance) (Heizer); "time": normal x (1 + allowance).
    """
    t = numbers(observed_times, "observed_times", strictly_positive=True)
    r = positive(rating, "rating")
    a = probability(allowance, "allowance", open_interval=False)
    if a >= 1:
        raise ValueError("allowance must be below 1 (for example 0.15 for 15%).")
    normal = float(t.mean()) * r
    std = (
        normal / (1 - a)
        if check_choice(allowance_on, "allowance_on", ("job", "time")) == "job"
        else normal * (1 + a)
    )
    lines = [
        M(
            "Normal time {n}; standard time {s} per unit.",
            "Waktu normal {n}; waktu standar {s} per unit.",
            n=fmt(normal, 3),
            s=fmt(std, 3),
        )
    ]
    return ops_report(
        method=("Time study", "Studi waktu"),
        about=(
            "Sets a fair standard time for a task from timed observations.",
            "Menetapkan waktu standar yang wajar untuk sebuah tugas dari pengamatan berwaktu.",
        ),
        sections=[Section(("Standard time", "Waktu standar"), list(lines))],
        values={"average_observed": float(t.mean()), "normal_time": normal, "standard_time": std},
    )


def work_sampling_size(proportion: float, accuracy: float, confidence: float = 0.95) -> OpsReport:
    """Observations needed for a work sampling study: n = z^2 p (1 - p) / h^2 (Heizer et al., 2020, ch. 10)."""
    p = probability(proportion, "proportion")
    h = probability(accuracy, "accuracy")
    z = float(stats.norm.isf((1 - probability(confidence, "confidence")) / 2))
    n = int(np.ceil(z**2 * p * (1 - p) / h**2 - 1e-9))
    lines = [M("Take {n} random observations.", "Lakukan {n} pengamatan acak.", n=n)]
    return ops_report(
        method=("Work sampling sample size", "Ukuran sampel work sampling"),
        about=(
            "How many random observations give the share of time with the wanted accuracy.",
            "Berapa banyak pengamatan acak yang memberi porsi waktu dengan akurasi yang diinginkan.",
        ),
        sections=[Section(("Sample size", "Ukuran sampel"), list(lines))],
        values={"n": n, "z": z},
    )


def overbooking(
    no_show_mean: float, no_show_sd: float, revenue: float, bump_cost: float, discrete: bool = True
) -> OpsReport:
    """How many reservations to accept beyond capacity, when some customers do not show up.

    The best overbooking level x satisfies P(no-shows < x) = Cu / (Cu + Co),
    with Cu the lost revenue of an empty seat and Co the cost of turning a
    customer away (Stevenson, 2021, ch. 4 supplement; Netessine & Shumsky, 2002),
    for normally distributed no-shows.
    """
    mu = positive(no_show_mean, "no_show_mean", allow_zero=True)
    sd = positive(no_show_sd, "no_show_sd")
    cu = positive(revenue, "revenue")
    co = positive(bump_cost, "bump_cost")
    cr = cu / (cu + co)
    x = mu + float(stats.norm.ppf(cr)) * sd
    xx = max(0.0, float(np.round(x)) if discrete else x)
    lines = [
        M(
            "Accept about {x} reservations above capacity (critical ratio {cr}).",
            "Terima sekitar {x} reservasi di atas kapasitas (rasio kritis {cr}).",
            x=fmt(xx, 1),
            cr=fmt(cr, 3),
        )
    ]
    return ops_report(
        method=("Overbooking", "Overbooking"),
        about=(
            "Balances empty seats or rooms against turning away booked customers.",
            "Menyeimbangkan kursi atau kamar kosong dengan menolak pelanggan yang sudah memesan.",
        ),
        sections=[Section(("Overbooking level", "Tingkat overbooking"), list(lines))],
        values={"overbook": xx, "critical_ratio": cr},
    )


def servqual(data: pd.DataFrame, pairs: Mapping[str, Sequence[tuple[str, str]]]) -> OpsReport:
    """SERVQUAL gap analysis: perception minus expectation for each service quality dimension.

    Parameters
    ----------
    data : DataFrame
        One row per respondent.
    pairs : dict
        For each dimension (tangibles, reliability, responsiveness, assurance,
        empathy), a list of (perception column, expectation column) pairs.

    Notes
    -----
    Gap = mean(P - E) per dimension with a paired t-test (Parasuraman,
    Zeithaml & Berry, 1988). A negative gap means service falls short of
    expectations.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a DataFrame with one row per respondent.")
    rows = []
    for dim, items in pairs.items():
        if not items:
            raise ValueError(f"Dimension {dim!r} has no item pairs.")
        diffs = []
        for p_col, e_col in items:
            for col in (p_col, e_col):
                if col not in data.columns:
                    raise KeyError(f"No column called {col!r}.")
            diffs.append(
                pd.to_numeric(data[p_col], errors="coerce") - pd.to_numeric(data[e_col], errors="coerce")
            )
        g = pd.concat(diffs, axis=1).mean(axis=1).dropna().to_numpy()
        if g.size < 2:
            raise ValueError(f"Dimension {dim!r} needs at least 2 complete respondents.")
        t = stats.ttest_1samp(g, 0) if g.std() > 0 else None
        rows.append(
            {
                "dimension": str(dim),
                "gap": float(g.mean()),
                "t": np.nan if t is None else float(t.statistic),
                "p_value": np.nan if t is None else float(t.pvalue),
                "n": g.size,
            }
        )
    tab = pd.DataFrame(rows).sort_values("gap").reset_index(drop=True)
    worst = tab.iloc[0]
    neg = tab[(tab["gap"] < 0) & (tab["p_value"] < 0.05)]
    lines = [
        M(
            "Largest shortfall: {d} (gap {g}). {k} dimension(s) fall clearly short of expectations.",
            "Kekurangan terbesar: {d} (kesenjangan {g}). {k} dimensi jelas di bawah harapan.",
            d=str(worst["dimension"]),
            g=fmt(float(worst["gap"]), 3),
            k=len(neg),
        )
    ]
    check: Result = ops_check(
        key="servqual",
        name=M("Does the service meet expectations?", "Apakah layanan memenuhi harapan?"),
        checks=M(
            "Mean perception minus expectation per dimension (paired t-tests).",
            "Rata-rata persepsi dikurangi harapan per dimensi (uji t berpasangan).",
        ),
        verdict=M(
            "Yes, no dimension falls clearly short.", "Ya, tidak ada dimensi yang jelas di bawah harapan."
        )
        if neg.empty
        else M("No: {d} fall short.", "Tidak: {d} di bawah harapan.", d=", ".join(neg["dimension"])),
        meaning=M(
            "Customers get what they expect or better.", "Pelanggan mendapat sesuai harapan atau lebih."
        )
        if neg.empty
        else M(
            "Customers expect more than they get on these dimensions.",
            "Pelanggan mengharapkan lebih dari yang mereka terima pada dimensi ini.",
        ),
        next_step=M("Keep monitoring.", "Terus pantau.")
        if neg.empty
        else M(
            "Improve the dimension with the largest gap first.",
            "Perbaiki dulu dimensi dengan kesenjangan terbesar.",
        ),
        statistic=float(worst["gap"]),
        problem=not neg.empty,
        statistic_name="largest gap",
        outcome="meets" if neg.empty else "falls_short",
    )
    return ops_report(
        method=("SERVQUAL gap analysis", "Analisis kesenjangan SERVQUAL"),
        about=(
            "Compares what customers expected with what they got, for each part of service quality.",
            "Membandingkan harapan pelanggan dengan yang mereka terima, untuk setiap aspek mutu layanan.",
        ),
        sections=[
            Section(
                ("Gaps", "Kesenjangan"),
                list(lines),
                table=tab,
                table_id_columns={"dimension": "dimensi", "gap": "kesenjangan"},
                digits=3,
            )
        ],
        values={"gaps": dict(zip(tab["dimension"], tab["gap"], strict=True))},
        tables={"gaps": tab},
        results=[check],
    )
