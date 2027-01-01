"""Project scheduling: CPM, PERT, crashing and Gantt charts (added in 0.5.0).

One call each, from a table of activities (one row per activity):

- :func:`cpm` - the critical path method: the shortest time the project can take, which
  activities have no room to slip (the critical path) and how much room the others have.
- :func:`pert` - the same with three time guesses per activity, plus the chance of finishing
  by a date you choose.
- :func:`crash` - the cheapest way to finish sooner by paying to speed up activities.
- :func:`gantt` - a Gantt chart of any of these schedules.

The numbers match the worked examples in Heizer, Render & Munson, *Operations Management*
(the Milwaukee Paper Manufacturing project) and Meredith & Mantel, *Project Management*; see
``tests/test_projects.py``. Links are finish-to-start; start-to-start, finish-to-finish and lags
are planned for 0.6.0.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats

from ._advice_core import Msg
from ._calc import CalcResult, Figure, M, add_columns, calc, money, need_matplotlib, num, pct, unit_msgs
from ._network import (
    Network,
    as_frame,
    build_network,
    critical_paths,
    find_column,
    finite_number,
    numbers,
    passes,
    path_text,
)

__all__ = ["cpm", "pert", "crash", "gantt", "parse_activities"]

add_columns(
    {
        "activity": "aktivitas",
        "predecessors": "pendahulu",
        "duration": "durasi",
        "early_start": "mulai_paling_awal",
        "early_finish": "selesai_paling_awal",
        "late_start": "mulai_paling_lambat",
        "late_finish": "selesai_paling_lambat",
        "total_float": "kelonggaran_total",
        "free_float": "kelonggaran_bebas",
        "critical": "kritis",
        "optimistic": "optimis",
        "most_likely": "paling_mungkin",
        "pessimistic": "pesimis",
        "expected": "harapan",
        "variance": "varians",
        "sd": "simpangan_baku",
        "crash_duration": "durasi_crash",
        "cost": "biaya",
        "crash_cost": "biaya_crash",
        "cost_per_period": "biaya_per_periode",
        "max_cut": "pengurangan_maks",
        "cut": "dikurangi",
        "new_duration": "durasi_baru",
        "extra_cost": "biaya_tambahan",
        "project_length": "lama_proyek",
        "direct_cost": "biaya_langsung",
        "indirect_cost": "biaya_tidak_langsung",
        "total_cost": "biaya_total",
        "deadline": "tenggat",
        "probability": "peluang",
    }
)


def _schedule_table(net: Network, d: np.ndarray, p: Any) -> pd.DataFrame:
    crit = p.critical()
    return pd.DataFrame(
        {
            "activity": net.names,
            "predecessors": [", ".join(net.names[q] for q in net.preds[i]) or "-" for i in range(net.size)],
            "duration": d,
            "early_start": p.es,
            "early_finish": p.ef,
            "late_start": p.ls,
            "late_finish": p.lf,
            "total_float": p.total_float,
            "free_float": p.free_float,
            "critical": crit,
        }
    )


def _with(x: float, unit: Msg) -> Msg:
    """A number followed by its unit, in both languages."""
    return M("{x} {u}", "{x} {u}", x=num(x), u=unit)


def _gantt_plot(result: CalcResult, ax: Any = None, **kwargs: Any) -> Any:
    return gantt(result, ax=ax, **kwargs)


def cpm(
    activities: Any,
    *,
    activity: str | None = None,
    predecessors: str | None = None,
    duration: str | None = None,
    unit: str = "days",
) -> CalcResult:
    """Critical path method: how long the project takes and which activities cannot slip.

    Parameters
    ----------
    activities : DataFrame, list of dicts or dict of columns
        One row per activity, with its name, its predecessors (the activities that must finish
        first, written like ``"A, B"``; leave empty for none) and its duration. Column names
        such as ``activity``, ``predecessors`` and ``duration`` (or ``aktivitas``,
        ``pendahulu``, ``durasi``) are found by themselves.
    activity, predecessors, duration : str, optional
        Your own column names, if they differ.
    unit : str, default "days"
        The time unit, used only in the text ("weeks", "hari", ...).

    Returns
    -------
    CalcResult
        ``values["duration"]`` is the project length, ``values["critical_paths"]`` the critical
        path(s); the table has the early and late start and finish and the float of each
        activity. ``result.plot()`` draws a Gantt chart.

    Examples
    --------
    >>> import plainmetrics as pm
    >>> plan = [
    ...     {"activity": "A", "predecessors": "", "duration": 2},
    ...     {"activity": "B", "predecessors": "A", "duration": 3},
    ... ]
    >>> pm.cpm(plan).values["duration"]
    5.0
    """
    func = "cpm"
    U, U1 = unit_msgs(unit)
    df = as_frame(activities, func)
    net = build_network(df, func, activity, predecessors)
    d = numbers(df, duration or find_column(df, "duration", func) or "", func)
    p = passes(net, d)
    paths = critical_paths(net, p)
    table = _schedule_table(net, d, p)
    noncrit = table.loc[~table["critical"]].sort_values("total_float")
    n_crit = int(table["critical"].sum())
    if len(noncrit) == 1:
        most = noncrit.iloc[-1]
        slack_msg = M(
            "The other activity, {name}, can slip up to {tf} {unit} without delaying the end.",
            "Satu aktivitas lainnya, {name}, boleh terlambat hingga {tf} {unit} tanpa memundurkan akhir proyek.",
            name=most["activity"],
            tf=num(float(most["total_float"])),
            unit=U,
        )
    elif len(noncrit):
        most = noncrit.iloc[-1]
        slack_msg = M(
            "The other {k} activities can slip a little without delaying the end; {name} has the most room "
            "({tf} {unit}).",
            "{k} aktivitas lainnya boleh sedikit terlambat tanpa memundurkan akhir proyek; {name} punya ruang "
            "paling besar ({tf} {unit}).",
            k=len(noncrit),
            name=most["activity"],
            tf=num(float(most["total_float"])),
            unit=U,
        )
    else:
        slack_msg = M(
            "Every activity is critical: nothing can slip without delaying the end.",
            "Semua aktivitas kritis: tidak ada yang boleh terlambat tanpa memundurkan akhir proyek.",
        )
    many = len(paths) > 1
    return calc(
        name=M("Critical path method (CPM)", "Metode jalur kritis (CPM)"),
        key="cpm",
        works_out=M(
            "The shortest time the whole project can take, and which activities have no room to slip.",
            "Waktu tersingkat seluruh proyek, dan aktivitas mana yang tidak punya ruang untuk terlambat.",
        ),
        answer=M(
            "The project takes {dur} {unit}. Critical path{s}: {paths}.",
            "Proyek butuh {dur} {unit}. Jalur kritis: {paths}.",
            dur=num(p.duration),
            unit=U,
            s="s" if many else "",
            paths=path_text(paths),
        ),
        meaning=M(
            "The {n} critical activities set the finish date: if any of them is one {unit} late, the whole project "
            "is one {unit} late. {slack}",
            "{n} aktivitas kritis menentukan tanggal selesai: jika salah satunya terlambat satu {unit}, seluruh "
            "proyek ikut terlambat satu {unit}. {slack}",
            n=n_crit,
            unit=U1,
            slack=slack_msg,
        ),
        next_step=M(
            "Watch the critical activities most closely. If the time guesses are uncertain, use pm.pert or "
            "pm.schedule_risk; to finish sooner for money, use pm.crash. result.plot() draws a Gantt chart.",
            "Awasi aktivitas kritis paling ketat. Jika perkiraan waktunya tidak pasti, gunakan pm.pert atau "
            "pm.schedule_risk; untuk selesai lebih cepat dengan biaya tambahan, gunakan pm.crash. result.plot() "
            "menggambar diagram Gantt.",
        ),
        figures=[
            Figure(M("project length", "lama proyek"), p.duration, _with(p.duration, U)),
            Figure(M("critical activities", "aktivitas kritis"), n_crit, str(n_crit)),
        ],
        tables={"schedule": table},
        table_titles={"schedule": M("Schedule of every activity", "Jadwal setiap aktivitas")},
        values={"duration": p.duration, "critical_paths": paths, "unit": unit},
        plotter=_gantt_plot,
    )


def pert(
    activities: Any,
    deadline: float | None = None,
    *,
    activity: str | None = None,
    predecessors: str | None = None,
    optimistic: str | None = None,
    most_likely: str | None = None,
    pessimistic: str | None = None,
    unit: str = "days",
) -> CalcResult:
    """PERT: a schedule from three time guesses, and the chance of finishing by a deadline.

    Each activity gets an optimistic (a), most likely (m) and pessimistic (b) time. PERT uses the
    expected time (a + 4m + b) / 6 and the variance ((b - a) / 6)^2, finds the critical path with
    the expected times, and treats the project length as a bell curve whose variance is the sum of
    the critical activities' variances.

    Parameters
    ----------
    activities : DataFrame, list of dicts or dict of columns
        Columns for the name, predecessors, ``optimistic``, ``most_likely`` and ``pessimistic``.
    deadline : float, optional
        A finish time; the result gives the chance of finishing by then.
    unit : str, default "days"

    Returns
    -------
    CalcResult
        ``values`` has ``expected_duration``, ``sd``, ``variance``, and with a deadline,
        ``probability`` and ``z``.

    Notes
    -----
    When several paths are critical, the one with the largest variance is used (the cautious
    choice, as Meredith & Mantel advise). The bell-curve shortcut ignores paths that are nearly
    critical; :func:`plainmetrics.schedule_risk` simulates every path and is more honest then.
    """
    func = "pert"
    U, U1 = unit_msgs(unit)
    df = as_frame(activities, func)
    net = build_network(df, func, activity, predecessors)
    a = numbers(df, optimistic or find_column(df, "optimistic", func) or "", func)
    m = numbers(df, most_likely or find_column(df, "most_likely", func) or "", func)
    b = numbers(df, pessimistic or find_column(df, "pessimistic", func) or "", func)
    bad = np.flatnonzero((a > m) | (m > b))
    if bad.size:
        names = ", ".join(net.names[i] for i in bad[:5])
        raise ValueError(
            f"pert: each activity needs optimistic <= most likely <= pessimistic; not true for {names}."
        )
    te = (a + 4 * m + b) / 6
    var = ((b - a) / 6) ** 2
    p = passes(net, te)
    paths = critical_paths(net, p)
    index = {n: i for i, n in enumerate(net.names)}
    path_vars = [float(sum(var[index[x]] for x in path)) for path in paths]
    k = int(np.argmax(path_vars))
    total_var = path_vars[k]
    sd = float(np.sqrt(total_var))
    table = _schedule_table(net, te, p)
    table.insert(2, "optimistic", a)
    table.insert(3, "most_likely", m)
    table.insert(4, "pessimistic", b)
    table = table.rename(columns={"duration": "expected"})
    table.insert(6, "variance", var)
    values: dict[str, Any] = {
        "expected_duration": p.duration,
        "variance": total_var,
        "sd": sd,
        "critical_paths": paths,
        "path_used": paths[k],
        "unit": unit,
    }
    figures = [
        Figure(M("expected length", "lama harapan"), p.duration, _with(p.duration, U)),
        Figure(M("standard deviation", "simpangan baku"), sd, _with(sd, U)),
    ]
    warning: bool | None = None
    tables = {"schedule": table}
    if deadline is not None:
        deadline = finite_number(deadline, "deadline", func)
        if sd > 0:
            z = (deadline - p.duration) / sd
            prob = float(stats.norm.cdf(z))
        else:
            z = float("inf") if deadline >= p.duration else float("-inf")
            prob = 1.0 if deadline >= p.duration else 0.0
        values.update(deadline=deadline, z=z, probability=prob)
        figures.append(
            Figure(
                M("chance of finishing by {d}", "peluang selesai pada {d}", d=num(deadline)), prob, pct(prob)
            )
        )
        warning = prob < 0.5
        quantiles = [0.5, 0.8, 0.9, 0.95]
        tables["finish_times"] = pd.DataFrame(
            {"probability": quantiles, "deadline": [p.duration + sd * stats.norm.ppf(q) for q in quantiles]}
        )
        answer = M(
            "The project is expected to take {dur} {unit} (give or take {sd}); the chance of finishing by {dl} is "
            "{prob} (z = {z}).",
            "Proyek diperkirakan butuh {dur} {unit} (kurang lebih {sd}); peluang selesai pada {dl} adalah {prob} "
            "(z = {z}).",
            dur=num(p.duration),
            unit=U,
            sd=num(sd),
            dl=num(deadline),
            prob=pct(prob),
            z=num(z, 2),
        )
        if prob < 0.5:
            meaning = M(
                "The deadline is more likely to be missed than met. To be 80% sure you would need about {p80} {unit}.",
                "Tenggat ini lebih mungkin terlewat daripada tercapai. Untuk yakin 80% Anda butuh sekitar {p80} {unit}.",
                p80=num(p.duration + sd * stats.norm.ppf(0.8)),
                unit=U,
            )
        else:
            meaning = M(
                "The deadline is more likely to be met than missed. To be 80% sure you would need about {p80} {unit}.",
                "Tenggat ini lebih mungkin tercapai daripada terlewat. Untuk yakin 80% Anda butuh sekitar {p80} "
                "{unit}.",
                p80=num(p.duration + sd * stats.norm.ppf(0.8)),
                unit=U,
            )
        tables_titles = {
            "finish_times": M(
                "Finish time for each level of confidence", "Waktu selesai untuk tiap tingkat keyakinan"
            )
        }
    else:
        answer = M(
            "The project is expected to take {dur} {unit}, give or take {sd} (one standard deviation). Critical path: "
            "{path}.",
            "Proyek diperkirakan butuh {dur} {unit}, kurang lebih {sd} (satu simpangan baku). Jalur kritis: {path}.",
            dur=num(p.duration),
            unit=U,
            sd=num(sd),
            path=path_text([paths[k]]),
        )
        meaning = M(
            "About two times in three the project should end within one standard deviation of {dur}. Give a deadline "
            "to get the chance of meeting it.",
            "Kira-kira dua dari tiga kali proyek akan selesai dalam satu simpangan baku dari {dur}. Beri tenggat untuk "
            "mengetahui peluang mencapainya.",
            dur=num(p.duration),
        )
        tables_titles = {}
    return calc(
        name=M("PERT schedule", "Jadwal PERT"),
        key="pert",
        works_out=M(
            "The expected project length from three time guesses per activity, how uncertain it is, and the chance of "
            "meeting a deadline.",
            "Lama proyek yang diharapkan dari tiga perkiraan waktu per aktivitas, seberapa tidak pasti, dan peluang "
            "memenuhi tenggat.",
        ),
        answer=answer,
        meaning=meaning,
        next_step=M(
            "Near-critical paths can also make the project late, which PERT ignores. Check with pm.schedule_risk, "
            "which simulates every path, and focus on the activities with the largest variance.",
            "Jalur yang hampir kritis juga bisa membuat proyek terlambat, dan PERT mengabaikannya. Periksa dengan "
            "pm.schedule_risk, yang menyimulasikan semua jalur, dan fokus pada aktivitas dengan varians terbesar.",
        ),
        figures=figures,
        tables=tables,
        table_titles={
            "schedule": M("PERT times for every activity", "Waktu PERT setiap aktivitas"),
            **tables_titles,
        },
        values=values,
        warning=warning,
        plotter=_gantt_plot,
    )


def crash(
    activities: Any,
    target: float | None = None,
    *,
    indirect_cost: float | None = None,
    activity: str | None = None,
    predecessors: str | None = None,
    duration: str | None = None,
    crash_duration: str | None = None,
    cost: str | None = None,
    crash_cost: str | None = None,
    unit: str = "days",
) -> CalcResult:
    """Crashing: the cheapest way to shorten a project by paying to speed up activities.

    Each activity has a normal time and cost and a crash time and cost (the fastest it can go and
    what that costs). Cost per period cut is assumed to be constant (a straight line between
    normal and crash), as in the textbooks.

    Parameters
    ----------
    activities : DataFrame, list of dicts or dict of columns
        Columns for the name, predecessors, ``duration`` (normal time), ``crash_duration``,
        ``cost`` (normal cost) and ``crash_cost``.
    target : float, optional
        The project length you want. Left out, the result shows every length from normal down to
        the fastest possible.
    indirect_cost : float, optional
        Overhead per period (rent, supervision...). With it, the result also finds the length with
        the lowest total cost.
    unit : str, default "days"

    Returns
    -------
    CalcResult
        The ``plan`` table lists how much to cut from each activity; the ``tradeoff`` table gives
        the lowest extra cost for each project length.

    Notes
    -----
    Solved exactly as a linear programme (scipy's HiGHS), not by the step-by-step hand method,
    so it never misses a cheaper combination when several paths are critical.
    """
    func = "crash"
    U, U1 = unit_msgs(unit)
    df = as_frame(activities, func)
    net = build_network(df, func, activity, predecessors)
    d = numbers(df, duration or find_column(df, "duration", func) or "", func)
    c = numbers(df, crash_duration or find_column(df, "crash_duration", func) or "", func)
    cn = numbers(df, cost or find_column(df, "cost", func) or "", func)
    cc = numbers(df, crash_cost or find_column(df, "crash_cost", func) or "", func)
    if (c > d).any():
        names = ", ".join(net.names[i] for i in np.flatnonzero(c > d)[:5])
        raise ValueError(f"crash: the crash time cannot be longer than the normal time ({names}).")
    max_cut = d - c
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = np.where(max_cut > 0, (cc - cn) / np.where(max_cut > 0, max_cut, 1), 0.0)
    if (slope < -1e-12).any():
        names = ", ".join(net.names[i] for i in np.flatnonzero(slope < -1e-12)[:5])
        raise ValueError(f"crash: crashing should cost more, not less ({names}); check the crash costs.")
    normal = passes(net, d).duration
    fastest = passes(net, c).duration
    normal_cost = float(cn.sum())

    def solve(length: float) -> tuple[float, np.ndarray]:
        y = _crash_lp(net, d, max_cut, slope, length)
        return float(slope @ y), y

    # Trade-off curve, one row per whole period (plus the fastest length).
    lengths = list(np.arange(np.floor(normal), fastest - 1e-9, -1.0))
    if not lengths or lengths[0] != normal:
        lengths.insert(0, normal)
    if abs(lengths[-1] - fastest) > 1e-9:
        lengths.append(fastest)
    rows = []
    for length in lengths:
        extra, _ = solve(length)
        rows.append({"project_length": length, "extra_cost": extra, "direct_cost": normal_cost + extra})
    tradeoff = pd.DataFrame(rows)
    values: dict[str, Any] = {"normal_length": normal, "fastest_length": fastest, "normal_cost": normal_cost}
    figures = [
        Figure(M("normal length", "lama normal"), normal, _with(normal, U)),
        Figure(M("fastest length", "lama tercepat"), fastest, _with(fastest, U)),
    ]
    if indirect_cost is not None:
        indirect_cost = finite_number(indirect_cost, "indirect_cost", func)
        if indirect_cost < 0:
            raise ValueError("crash: indirect_cost must be 0 or more (overhead per period).")
        tradeoff["indirect_cost"] = indirect_cost * tradeoff["project_length"]
        tradeoff["total_cost"] = tradeoff["direct_cost"] + tradeoff["indirect_cost"]
        best = tradeoff.loc[tradeoff["total_cost"].idxmin()]
        values.update(best_length=float(best["project_length"]), best_total_cost=float(best["total_cost"]))
        figures.append(
            Figure(
                M("cheapest total at", "total termurah pada"),
                best["project_length"],
                _with(float(best["project_length"]), U),
            )
        )
        if target is None:
            target = float(best["project_length"])
    if target is not None:
        target = finite_number(target, "target", func)
        if target < fastest - 1e-9:
            raise ValueError(
                f"crash: the project cannot be shorter than {num(fastest)} {unit}, even with every activity crashed."
            )
        extra, y = solve(min(target, normal))
        y[np.abs(y) < 1e-9] = 0.0
        new_d = d - y
        plan = pd.DataFrame(
            {
                "activity": net.names,
                "duration": d,
                "crash_duration": c,
                "cost_per_period": slope,
                "max_cut": max_cut,
                "cut": y,
                "new_duration": new_d,
                "extra_cost": slope * y,
            }
        )
        cut_names = [f"{net.names[i]} by {num(y[i])}" for i in range(net.size) if y[i] > 0]
        cut_names_id = [f"{net.names[i]} sebanyak {num(y[i])}" for i in range(net.size) if y[i] > 0]
        values.update(
            target=target,
            extra_cost=extra,
            total_direct_cost=normal_cost + extra,
            cuts=dict(zip(net.names, y.tolist(), strict=True)),
        )
        figures.append(Figure(M("extra cost", "biaya tambahan"), extra, money(extra)))
        if cut_names:
            answer = M(
                "To finish in {t} {unit} instead of {n}, cut {cuts}. The extra cost is {x} (lowest possible).",
                "Untuk selesai dalam {t} {unit}, bukan {n}, kurangi {cuts}. Biaya tambahannya {x} (serendah mungkin).",
                t=num(target),
                n=num(normal),
                unit=U,
                cuts=M(", ".join(cut_names), ", ".join(cut_names_id)),
                x=money(extra),
            )
        else:
            answer = M(
                "The project already takes {n} {unit}, so nothing needs to be cut for {t}.",
                "Proyek sudah butuh {n} {unit}, jadi tidak ada yang perlu dikurangi untuk {t}.",
                n=num(normal),
                t=num(target),
                unit=U,
            )
        tables = {"plan": plan, "tradeoff": tradeoff}
    else:
        answer = M(
            "The project can go from {n} down to {f} {unit}; going all the way costs {x} more.",
            "Proyek bisa dipercepat dari {n} hingga {f} {unit}; percepatan penuh menambah biaya {x}.",
            n=num(normal),
            f=num(fastest),
            unit=U,
            x=money(float(tradeoff["extra_cost"].iloc[-1])),
        )
        tables = {"tradeoff": tradeoff}
    return calc(
        name=M("Project crashing (time-cost trade-off)", "Percepatan proyek (crashing)"),
        key="crash",
        works_out=M(
            "Which activities to speed up, and by how much, to finish sooner for the least extra money.",
            "Aktivitas mana yang dipercepat, dan seberapa banyak, agar selesai lebih cepat dengan biaya tambahan "
            "paling kecil.",
        ),
        answer=answer,
        meaning=M(
            "Only critical activities are worth paying for: speeding up an activity with float buys no time. Each extra "
            "{unit} usually costs more than the one before, because the cheap cuts are used first.",
            "Hanya aktivitas kritis yang layak dibayar: mempercepat aktivitas yang punya kelonggaran tidak menghemat "
            "waktu. Setiap {unit} tambahan biasanya lebih mahal daripada sebelumnya, karena pengurangan murah dipakai "
            "lebih dulu.",
            unit=U1,
        ),
        next_step=M(
            "Check that the crash times are realistic with the people doing the work. Give indirect_cost to find the "
            "length with the lowest total cost, and rerun pm.cpm on the new durations.",
            "Pastikan waktu crash realistis dengan orang yang mengerjakannya. Isi indirect_cost untuk mencari lama "
            "proyek dengan biaya total terendah, lalu jalankan ulang pm.cpm dengan durasi baru.",
        ),
        figures=figures,
        tables=tables,
        table_titles={
            "plan": M("What to cut from each activity", "Pengurangan untuk setiap aktivitas"),
            "tradeoff": M("Lowest cost for each project length", "Biaya terendah untuk setiap lama proyek"),
        },
        values=values,
    )


def _crash_lp(
    net: Network, d: np.ndarray, max_cut: np.ndarray, slope: np.ndarray, length: float
) -> np.ndarray:
    """Least-cost cuts y for a project length, by linear programming.

    Variables: y (cut per activity) then s (start per activity). Minimise slope @ y subject to
    s_j >= s_i + d_i - y_i for each link i -> j, s_i + d_i - y_i <= length, 0 <= y <= max_cut, s >= 0.
    """
    n = net.size
    rows: list[np.ndarray] = []
    rhs: list[float] = []
    for j in range(n):
        for i in net.preds[j]:
            r = np.zeros(2 * n)
            r[i] = -1.0  # -y_i
            r[n + i] = 1.0  # +s_i
            r[n + j] = -1.0  # -s_j
            rows.append(r)
            rhs.append(-d[i])
    for i in range(n):
        if not net.succs[i]:
            r = np.zeros(2 * n)
            r[i] = -1.0
            r[n + i] = 1.0
            rows.append(r)
            rhs.append(length - d[i])
    cost = np.concatenate([slope, np.zeros(n)])
    bounds = [(0.0, float(mc)) for mc in max_cut] + [(0.0, None)] * n
    res = optimize.linprog(cost, A_ub=np.array(rows), b_ub=np.array(rhs), bounds=bounds, method="highs")
    if not res.success:  # pragma: no cover - lengths are checked to be reachable first
        raise ValueError(f"crash: no plan reaches a length of {num(length)}.")
    return np.asarray(res.x[:n], dtype=float)


def gantt(schedule: Any, ax: Any = None, *, title: str | None = None) -> Any:
    """Draw a Gantt chart: one bar per activity from its early start, critical ones in red.

    Parameters
    ----------
    schedule : CalcResult or activity table
        A result of :func:`cpm` or :func:`pert` (bars from the early start, critical activities in
        red and float in grey), a result of :func:`plainmetrics.resource_plan` (bars from the new
        starts, moved activities in orange), or an activity table (then :func:`cpm` runs first).
        For a crashed plan, run :func:`cpm` on the new durations first.
    ax : matplotlib Axes, optional
    title : str, optional

    Returns
    -------
    matplotlib Axes
    """
    plt = need_matplotlib()
    if not isinstance(schedule, CalcResult):
        schedule = cpm(schedule)
    tab = schedule.tables.get("schedule")
    levelled = tab is not None and {"start", "shift", "duration"} <= set(tab.columns)
    needed = {"activity", "early_start", "early_finish", "total_float", "critical"}
    if tab is None or not (levelled or needed <= set(tab.columns)):
        raise ValueError(
            "gantt needs a schedule from pm.cpm, pm.pert or pm.resource_plan, or an activity table."
        )
    if ax is None:
        _, ax = plt.subplots(figsize=(8, max(2.5, 0.4 * len(tab) + 1)))
    ypos = np.arange(len(tab))[::-1]
    unit = schedule.values.get("unit", "")
    ax.set_xlabel(f"time ({unit})" if unit else "time")
    ax.set_yticks(ypos)
    ax.set_yticklabels(tab["activity"])
    if levelled:
        moved = ["#d97706" if s > 0 else "#2563eb" for s in tab["shift"]]
        ax.barh(ypos, tab["duration"], left=tab["start"], color=moved, height=0.6)
        ax.set_title(title or "Gantt chart after levelling (orange = moved)")
        return ax
    dur_col = "duration" if "duration" in tab.columns else "expected"
    colours = ["#b91c1c" if c else "#2563eb" for c in tab["critical"]]
    ax.barh(ypos, tab[dur_col], left=tab["early_start"], color=colours, height=0.6)
    floats = tab["total_float"].to_numpy(dtype=float)
    ax.barh(ypos, floats, left=tab["early_finish"], color="#cbd5e1", height=0.25)
    ax.set_title(title or "Gantt chart (red = critical, grey = float)")
    return ax


#: Column names for each count of numbers on a typed line (see :func:`parse_activities`).
_TYPED_COLUMNS: dict[int, tuple[str, ...]] = {
    1: ("duration",),
    3: ("optimistic", "most_likely", "pessimistic"),
    4: ("duration", "crash_duration", "cost", "crash_cost"),
}


def parse_activities(text: str) -> pd.DataFrame:
    """Turn typed lines into an activity table, for people who do not have a spreadsheet.

    One line per activity: ``name; numbers; predecessors``. The numbers are one duration, three
    time guesses (optimistic, most likely, pessimistic) or four crashing values (normal time, crash
    time, normal cost, crash cost), separated by spaces or commas. Predecessors are separated by
    commas; leave them out or write ``-`` for none. Empty lines and lines starting with ``#`` are
    skipped.

    >>> parse_activities("A; 2; -\nB; 3; A")["duration"].tolist()
    [2.0, 3.0]
    """
    if not isinstance(text, str):
        raise TypeError("parse_activities needs text: one line per activity, like 'B; 3; A'.")
    if len(text) > 500_000:
        raise ValueError("parse_activities: the text is too long (more than 500,000 characters).")
    rows: list[dict[str, Any]] = []
    width: int | None = None
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split(";")]
        if len(parts) not in (2, 3) or not parts[0]:
            raise ValueError(
                f"parse_activities: line {number} should look like 'name; numbers; predecessors' "
                f"(for example 'C; 2; A'); got {raw!r}."
            )
        try:
            vals = [float(v) for v in parts[1].replace(",", " ").split()]
        except ValueError:
            raise ValueError(
                f"parse_activities: line {number} has something that is not a number: {parts[1]!r}."
            ) from None
        if len(vals) not in _TYPED_COLUMNS:
            raise ValueError(
                f"parse_activities: line {number} needs 1, 3 or 4 numbers (duration; or optimistic, most likely, "
                f"pessimistic; or time, crash time, cost, crash cost); got {len(vals)}."
            )
        if width is not None and len(vals) != width:
            raise ValueError(
                f"parse_activities: every line needs the same count of numbers; line {number} differs."
            )
        width = len(vals)
        row: dict[str, Any] = {"activity": parts[0], "predecessors": parts[2] if len(parts) == 3 else ""}
        row.update(dict(zip(_TYPED_COLUMNS[width], vals, strict=True)))
        rows.append(row)
    if not rows:
        raise ValueError("parse_activities: no activities found. Type one line per activity, like 'A; 2; -'.")
    return as_frame(rows, "parse_activities")
