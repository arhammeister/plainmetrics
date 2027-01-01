"""Project risk, control and selection (added in 0.5.0).

One call each:

- :func:`schedule_risk` - Monte Carlo simulation of the schedule (and cost): P50/P80 finish,
  the chance of meeting a deadline, and how often each activity is critical (criticality index).
- :func:`earned_value` - earned value management (EVM): SV, CV, SPI, CPI, EAC, ETC, VAC, TCPI,
  earned schedule and an S-curve.
- :func:`resource_plan` - resource loading per period, and levelling to a limit (or smoothing).
- :func:`critical_chain` - critical chain buffers (Goldratt): cut safety, add project and feeding buffers.
- :func:`risk_register` - probability-impact scores and ratings, expected monetary value (EMV).
- :func:`compare_projects` - project selection: NPV, IRR, payback, discounted payback,
  profitability index, and a weighted scoring model (weights can come from ``pm.ahp``).
- :func:`npv`, :func:`irr` - the two numbers on their own.
- :func:`cost_estimate` - parametric cost estimate (cost = a x size^b) with a prediction interval.
  Learning curves are in ``pm.learning_curve`` (engineering and operations tools).

References: PMBOK Guide (7th ed.) and the PMI Practice Standard for Earned Value Management; Lipke,
"Schedule is Different" (earned schedule); Meredith & Mantel, *Project Management*; Kerzner,
*Project Management*; Goldratt, *Critical Chain*; Leach, *Critical Chain Project Management*.
"""

from __future__ import annotations

import heapq
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats

from ._advice_core import Msg
from ._calc import CalcResult, Figure, M, add_columns, calc, money, need_matplotlib, num, pct, unit_msgs
from ._network import (
    as_frame,
    build_network,
    critical_paths,
    find_column,
    finite_number,
    numbers,
    passes,
    path_text,
    vector_critical,
    vector_forward,
)

__all__ = [
    "schedule_risk",
    "earned_value",
    "resource_plan",
    "critical_chain",
    "risk_register",
    "compare_projects",
    "npv",
    "irr",
    "cost_estimate",
]

#: The most simulated runs one call may ask for (keeps memory use safe).
MAX_DRAWS = 1_000_000

#: The most random activity times one simulation may draw (runs x activities).
MAX_CELLS = 10_000_000

add_columns(
    {
        "criticality_index": "indeks_kekritisan",
        "mean_duration": "rata_rata_durasi",
        "quantity": "besaran",
        "finish_time": "waktu_selesai",
        "total_cost": "biaya_total",
        "period": "periode",
        "pv": "pv",
        "ev": "ev",
        "ac": "ac",
        "sv": "sv",
        "cv": "cv",
        "spi": "spi",
        "cpi": "cpi",
        "es": "es",
        "spi_t": "spi_t",
        "measure": "ukuran",
        "value": "nilai",
        "reading": "arti",
        "start": "mulai",
        "finish": "selesai",
        "resource": "sumber_daya",
        "load_before": "beban_sebelum",
        "load_after": "beban_sesudah",
        "shift": "geser",
        "planned_duration": "durasi_rencana",
        "cut_duration": "durasi_dipangkas",
        "safety_removed": "pengaman_dibuang",
        "on_chain": "di_rantai",
        "buffer": "penyangga",
        "feeds_into": "mengisi_ke",
        "size": "ukuran",
        "risk": "risiko",
        "impact": "dampak",
        "score": "skor",
        "rating": "tingkat",
        "emv": "emv",
        "count": "jumlah",
        "project": "proyek",
        "npv": "npv",
        "irr": "irr",
        "payback": "periode_pengembalian",
        "discounted_payback": "pengembalian_terdiskonto",
        "profitability_index": "indeks_profitabilitas",
        "weighted_score": "skor_tertimbang",
        "rank": "peringkat",
        "estimate": "perkiraan",
        "low": "bawah",
        "high": "atas",
    }
)


# --------------------------------------------------------------------------------------------------
# Monte Carlo schedule and cost risk
# --------------------------------------------------------------------------------------------------
def _draw(
    rng: np.random.Generator, a: np.ndarray, m: np.ndarray, b: np.ndarray, n: int, dist: str
) -> np.ndarray:
    """Draws (n x activities) from beta-PERT or triangular distributions; fixed where a == b."""
    width = b - a
    out = np.repeat(a[None, :], n, axis=0).astype(float)
    move = width > 0
    if not move.any():
        return out
    aa, mm, bb, ww = a[move], m[move], b[move], width[move]
    if dist == "triangular":
        draws = rng.triangular(aa, mm, bb, size=(n, int(move.sum())))
    else:
        alpha = 1 + 4 * (mm - aa) / ww
        beta = 1 + 4 * (bb - mm) / ww
        draws = aa + ww * rng.beta(alpha, beta, size=(n, int(move.sum())))
    out[:, move] = draws
    return out


def _risk_plot(result: CalcResult, ax: Any = None, **kwargs: Any) -> Any:
    plt = need_matplotlib()
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    draws = np.asarray(result.values["draws"])
    ax.hist(draws, bins=40, color="#93c5fd", edgecolor="white")
    for q, colour in (("p50", "#1d4ed8"), ("p80", "#b45309")):
        ax.axvline(result.values[q], color=colour, linestyle="--", label=q.upper())
    if result.values.get("deadline") is not None:
        ax.axvline(result.values["deadline"], color="#b91c1c", label="deadline")
    ax.set_xlabel(f"project length ({result.values['unit']})")
    ax.set_ylabel("simulated runs")
    ax.set_title("Simulated finish times")
    ax.legend()
    return ax


def schedule_risk(
    activities: Any,
    deadline: float | None = None,
    *,
    n: int = 10000,
    distribution: str = "pert",
    seed: int | None = 20270101,
    budget: float | None = None,
    activity: str | None = None,
    predecessors: str | None = None,
    unit: str = "days",
    optimistic: str | None = None,
    most_likely: str | None = None,
    pessimistic: str | None = None,
) -> CalcResult:
    """Monte Carlo schedule (and cost) risk: simulate the project many times.

    Each run draws every activity's time from its optimistic, most likely and pessimistic guesses,
    then works out the project length. Unlike :func:`plainmetrics.pert`, this counts every path, so
    a near-critical path that often becomes critical is not ignored.

    Parameters
    ----------
    activities : DataFrame, list of dicts or dict of columns
        Columns for the name, predecessors, ``optimistic``, ``most_likely`` and ``pessimistic``.
        Optional cost columns ``cost_low``, ``cost_likely`` and ``cost_high`` add a cost simulation.
    deadline : float, optional
        Finish time to test: the result gives the chance of meeting it.
    n : int, default 10000
        Number of simulated runs (up to 1,000,000).
    distribution : {"pert", "triangular"}, default "pert"
        Beta-PERT (the PMBOK choice; mean (a + 4m + b) / 6) or triangular.
    seed : int or None, default 20270101
        Fixes the random numbers so the answer repeats. ``None`` gives new numbers each time.
    budget : float, optional
        With cost columns: the chance of staying within this budget.
    activity, predecessors, optimistic, most_likely, pessimistic : str, optional
        Your own column names, if they differ.
    unit : str, default "days"

    Returns
    -------
    CalcResult
        ``values`` has ``mean``, ``sd``, ``p10``, ``p50``, ``p80``, ``p90``, ``p95``, the simulated
        ``draws``, ``probability`` (with a deadline) and, with costs, ``cost_p50`` and ``cost_p80``.
        The ``activities`` table gives each activity's criticality index (share of runs in which it
        was critical). ``result.plot()`` draws the histogram.

    Notes
    -----
    Activity times are drawn independently, as in most textbook simulations (Meredith & Mantel ch. 8);
    real risks that hit several activities together make the spread wider than shown.
    """
    func = "schedule_risk"
    U, _ = unit_msgs(unit)
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or not 100 <= int(n) <= MAX_DRAWS:
        raise ValueError(f"{func}: n (number of runs) must be a whole number from 100 to {MAX_DRAWS:,}.")
    n = int(n)
    if distribution not in ("pert", "triangular"):
        raise ValueError(f"{func}: distribution must be 'pert' or 'triangular'; got {distribution!r}.")
    df = as_frame(activities, func)
    net = build_network(df, func, activity, predecessors)
    if n * net.size > MAX_CELLS:
        raise ValueError(
            f"{func}: {n:,} runs x {net.size:,} activities is too many random draws (the limit is "
            f"{MAX_CELLS:,}). Use fewer runs, for example n={max(100, MAX_CELLS // net.size):,}."
        )
    a = numbers(df, optimistic or find_column(df, "optimistic", func) or "", func)
    m = numbers(df, most_likely or find_column(df, "most_likely", func) or "", func)
    b = numbers(df, pessimistic or find_column(df, "pessimistic", func) or "", func)
    if ((a > m) | (m > b)).any():
        bad = ", ".join(net.names[i] for i in np.flatnonzero((a > m) | (m > b))[:5])
        raise ValueError(
            f"{func}: each activity needs optimistic <= most likely <= pessimistic; not true for {bad}."
        )
    rng = np.random.default_rng(seed)
    d = _draw(rng, a, m, b, n, distribution)
    ef = vector_forward(net, d)
    total = ef.max(axis=1)
    crit = vector_critical(net, d, ef)
    ci = crit.mean(axis=0)
    qs = {f"p{q}": float(np.quantile(total, q / 100)) for q in (10, 50, 80, 90, 95)}
    mean, sd = float(total.mean()), float(total.std(ddof=1))
    planned = passes(net, m).duration
    acts = pd.DataFrame(
        {
            "activity": net.names,
            "optimistic": a,
            "most_likely": m,
            "pessimistic": b,
            "mean_duration": d.mean(axis=0),
            "criticality_index": ci,
        }
    ).sort_values("criticality_index", ascending=False, kind="stable")
    finish = pd.DataFrame({"probability": [0.1, 0.5, 0.8, 0.9, 0.95], "finish_time": list(qs.values())})
    values: dict[str, Any] = {
        "mean": mean,
        "sd": sd,
        **qs,
        "planned": planned,
        "draws": total,
        "unit": unit,
        "n": n,
    }
    figures = [
        Figure(M("P50", "P50"), qs["p50"], M("{x} {u}", "{x} {u}", x=num(qs["p50"]), u=U)),
        Figure(M("P80", "P80"), qs["p80"], M("{x} {u}", "{x} {u}", x=num(qs["p80"]), u=U)),
    ]
    tables: dict[str, pd.DataFrame] = {"finish_times": finish, "activities": acts}
    warning: bool | None = None
    chance_en, chance_id = "", ""
    if deadline is not None:
        deadline = finite_number(deadline, "deadline", func)
        prob = float((total <= deadline + 1e-12).mean())
        values.update(deadline=deadline, probability=prob)
        figures.append(Figure(M("chance by {d}", "peluang pada {d}", d=num(deadline)), prob, pct(prob)))
        warning = prob < 0.8
        chance_en = f" The chance of finishing by {num(deadline)} is {pct(prob)}."
        chance_id = f" Peluang selesai pada {num(deadline)} adalah {pct(prob)}."
    cost_cols = [find_column(df, r, func, required=False) for r in ("cost_low", "cost_likely", "cost_high")]
    cost_en, cost_id = "", ""
    if all(c is None for c in cost_cols):
        if budget is not None:
            raise ValueError(
                f"{func}: budget needs cost columns (cost_low, cost_likely and cost_high) to simulate the cost."
            )
    elif any(c is None for c in cost_cols):
        raise ValueError(
            f"{func}: for a cost simulation give all three columns cost_low, cost_likely and cost_high."
        )
    else:
        lo, li, hi = (numbers(df, str(c), func) for c in cost_cols)
        if ((lo > li) | (li > hi)).any():
            raise ValueError(f"{func}: each cost needs cost_low <= cost_likely <= cost_high.")
        cost = _draw(rng, lo, li, hi, n, distribution).sum(axis=1)
        cq = {f"cost_p{q}": float(np.quantile(cost, q / 100)) for q in (50, 80, 90)}
        values.update(cost_mean=float(cost.mean()), cost_draws=cost, **cq)
        tables["costs"] = pd.DataFrame({"probability": [0.5, 0.8, 0.9], "total_cost": list(cq.values())})
        figures.append(Figure(M("cost P80", "biaya P80"), cq["cost_p80"], money(cq["cost_p80"])))
        cost_en = f" Cost: P50 {money(cq['cost_p50'])}, P80 {money(cq['cost_p80'])}."
        cost_id = f" Biaya: P50 {money(cq['cost_p50'])}, P80 {money(cq['cost_p80'])}."
        if budget is not None:
            budget = finite_number(budget, "budget", func)
            pb = float((cost <= budget).mean())
            values.update(budget=budget, budget_probability=pb)
            cost_en += f" The chance of staying within {money(budget)} is {pct(pb)}."
            cost_id += f" Peluang tidak melebihi {money(budget)} adalah {pct(pb)}."
    top = acts.iloc[0]
    near = acts[(acts["criticality_index"] > 0.05) & (acts["criticality_index"] < 0.95)]
    if len(near):
        near_msg = M(
            "{k} activities are critical in some runs but not others (for example {name}, {ci} of runs), so watch "
            "them too.",
            "{k} aktivitas kritis di sebagian simulasi saja (misalnya {name}, {ci} simulasi), jadi awasi juga.",
            k=len(near),
            name=near.iloc[0]["activity"],
            ci=pct(float(near.iloc[0]["criticality_index"])),
        )
    else:
        near_msg = M(
            "The same activities are critical in almost every run, so the critical path is stable.",
            "Aktivitas yang sama kritis di hampir setiap simulasi, jadi jalur kritisnya stabil.",
        )
    return calc(
        name=M("Monte Carlo schedule risk", "Risiko jadwal Monte Carlo"),
        key="schedule_risk",
        works_out=M(
            "How long the project may take when every activity's time is uncertain, by simulating it {n} times.",
            "Berapa lama proyek mungkin berlangsung bila waktu setiap aktivitas tidak pasti, dengan menyimulasikannya "
            "{n} kali.",
            n=f"{n:,}",
        ),
        answer=M(
            "Half of the runs finish within {p50} {u} (P50) and 80% within {p80} {u} (P80).{chance}{cost}",
            "Separuh simulasi selesai dalam {p50} {u} (P50) dan 80% dalam {p80} {u} (P80).{chance}{cost}",
            p50=num(qs["p50"]),
            p80=num(qs["p80"]),
            u=U,
            chance=Msg(chance_en, chance_id),
            cost=Msg(cost_en, cost_id),
        ),
        meaning=M(
            "Using only the most likely times gives {plan} {u}, which is optimistic: delays on parallel paths add up. "
            "{top} is critical in {ci} of runs. {near}",
            "Jika hanya memakai waktu paling mungkin hasilnya {plan} {u}, dan itu terlalu optimis: keterlambatan di "
            "jalur paralel saling menumpuk. {top} kritis di {ci} simulasi. {near}",
            plan=num(planned),
            u=U,
            top=top["activity"],
            ci=pct(float(top["criticality_index"])),
            near=near_msg,
        ),
        next_step=M(
            "Promise a date near P80 rather than P50, and add the gap as a schedule reserve. Reduce risk first on the "
            "activities with the highest criticality index and widest range. result.plot() shows the spread.",
            "Janjikan tanggal sekitar P80, bukan P50, dan jadikan selisihnya cadangan jadwal. Kurangi risiko lebih dulu "
            "pada aktivitas dengan indeks kekritisan tertinggi dan rentang terlebar. result.plot() menunjukkan "
            "sebarannya.",
        ),
        figures=figures,
        tables=tables,
        table_titles={
            "finish_times": M(
                "Finish time for each level of confidence", "Waktu selesai untuk tiap tingkat keyakinan"
            ),
            "activities": M("How often each activity is critical", "Seberapa sering setiap aktivitas kritis"),
            "costs": M("Total cost for each level of confidence", "Biaya total untuk tiap tingkat keyakinan"),
        },
        values=values,
        warning=warning,
        plotter=_risk_plot,
    )


# --------------------------------------------------------------------------------------------------
# Earned value management
# --------------------------------------------------------------------------------------------------
_EVM_ALIASES = {
    "pv": ("pv", "planned_value", "bcws", "nilai_rencana", "rencana"),
    "ev": ("ev", "earned_value", "bcwp", "nilai_hasil", "hasil"),
    "ac": ("ac", "actual_cost", "acwp", "biaya_aktual", "aktual"),
}


def _evm_column(df: pd.DataFrame, role: str) -> np.ndarray:
    names = {str(c).strip().lower().replace(" ", "_"): c for c in df.columns}
    for alias in _EVM_ALIASES[role]:
        if alias in names:
            return np.asarray(pd.to_numeric(df[names[alias]], errors="coerce"), dtype=float)
    raise ValueError(
        f"earned_value needs a column for {role.upper()} (for example {', '.join(_EVM_ALIASES[role][:3])}). "
        f"Your columns are: {', '.join(map(str, df.columns))}."
    )


def _as_series(x: Any, name: str) -> np.ndarray:
    try:
        arr = np.atleast_1d(np.asarray(x, dtype=float))
    except (TypeError, ValueError):
        raise ValueError(
            f"earned_value: {name} must hold numbers (leave periods not reached yet empty or None)."
        ) from None
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(
            f"earned_value: {name} must be one number or a list of cumulative amounts per period."
        )
    if arr.size > 100_000:
        raise ValueError(f"earned_value: {name} is too long (more than 100,000 periods).")
    return arr


def _earned_schedule(pv: np.ndarray, ev_now: float) -> float:
    """Lipke's earned schedule: the time at which the plan expected today's EV."""
    c = int(np.sum(pv <= ev_now + 1e-12))
    if c >= pv.size:
        return float(pv.size)
    before = pv[c - 1] if c >= 1 else 0.0
    step = pv[c] - before
    return float(c + ((ev_now - before) / step if step > 0 else 0.0))


def _evm_plot(result: CalcResult, ax: Any = None, **kwargs: Any) -> Any:
    plt = need_matplotlib()
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    tab = result.tables.get("periods")
    if tab is None:
        raise ValueError("The S-curve needs amounts for several periods.")
    ax.plot(tab["period"], tab["pv"], label="PV (planned)", color="#6b7280")
    ax.plot(tab["period"], tab["ev"], label="EV (earned)", color="#047857", marker="o")
    ax.plot(tab["period"], tab["ac"], label="AC (actual cost)", color="#b91c1c", marker="s")
    ax.set_xlabel(f"period ({result.values['unit']})")
    ax.set_ylabel("cumulative amount")
    ax.set_title("S-curve")
    ax.legend()
    return ax


def earned_value(
    pv: Any,
    ev: Any = None,
    ac: Any = None,
    *,
    bac: float | None = None,
    unit: str = "months",
) -> CalcResult:
    """Earned value management (EVM): is the project on time and on budget, and where will it end?

    Parameters
    ----------
    pv : number, list of cumulative amounts, or DataFrame
        Planned value (PV, the budgeted cost of the work planned so far). A list gives the cumulative
        plan for each period, through the end of the project; a DataFrame may hold PV, EV and AC
        columns (``pv``, ``ev``, ``ac`` or ``planned_value``, ``earned_value``, ``actual_cost``).
    ev : number or list, optional
        Earned value (EV, the budgeted cost of the work actually done). Leave future periods empty.
    ac : number or list, optional
        Actual cost (AC) of the work done.
    bac : float, optional
        Budget at completion. Defaults to the last planned value when ``pv`` covers the whole plan.
    unit : str, default "months"
        The length of one period, for the text and the earned schedule.

    Returns
    -------
    CalcResult
        The ``measures`` table lists SV, CV, SPI, CPI, three EAC forecasts, ETC, VAC, TCPI and, with a
        period plan, earned schedule ES, SV(t), SPI(t) and the forecast finish IEAC(t).
        ``result.plot()`` draws the S-curve.

    Notes
    -----
    Formulas from the PMBOK Guide and the PMI Practice Standard for EVM: SV = EV - PV, CV = EV - AC,
    SPI = EV / PV, CPI = EV / AC, EAC = BAC / CPI (typical), AC + (BAC - EV) (atypical) and
    AC + (BAC - EV) / (CPI x SPI); ETC = EAC - AC; VAC = BAC - EAC; TCPI = (BAC - EV) / (BAC - AC).
    Earned schedule follows Lipke (2003): ES = C + (EV - PV_C) / (PV_C+1 - PV_C), SPI(t) = ES / AT,
    IEAC(t) = PD / SPI(t).
    """
    U, _ = unit_msgs(unit)
    if isinstance(pv, pd.DataFrame):
        df = pv
        pv_s, ev_s, ac_s = _evm_column(df, "pv"), _evm_column(df, "ev"), _evm_column(df, "ac")
    else:
        if ev is None or ac is None:
            raise ValueError("earned_value needs pv, ev and ac (or one table with all three).")
        pv_s, ev_s, ac_s = _as_series(pv, "pv"), _as_series(ev, "ev"), _as_series(ac, "ac")
    if ev_s.size != ac_s.size:
        raise ValueError(
            f"earned_value: ev and ac must cover the same periods; got {ev_s.size} EV and {ac_s.size} AC amounts."
        )
    if not np.isfinite(pv_s).all():
        raise ValueError("earned_value: every planned value (PV) must be a number.")
    if (pv_s < 0).any() or (np.nan_to_num(ev_s) < 0).any() or (np.nan_to_num(ac_s) < 0).any():
        raise ValueError("earned_value: PV, EV and AC cannot be negative.")
    done = np.flatnonzero(np.isfinite(ev_s) & np.isfinite(ac_s))
    if done.size == 0:
        raise ValueError("earned_value needs at least one period with both EV and AC.")
    now = int(done[-1])
    if now >= pv_s.size:
        raise ValueError("earned_value: the plan (PV) must cover at least as many periods as EV and AC.")
    series = pv_s.size > 1
    if series and (np.diff(pv_s) < -1e-9).any():
        raise ValueError(
            "earned_value: PV must be cumulative (never going down from one period to the next)."
        )
    PV, EV, AC = float(pv_s[now]), float(ev_s[now]), float(ac_s[now])
    if bac is None:
        if not series:
            raise ValueError("earned_value needs bac (budget at completion) when only one period is given.")
        bac = float(pv_s[-1])
    bac = float(bac)
    if bac <= 0 or not math.isfinite(bac):
        raise ValueError("earned_value: bac (budget at completion) must be above 0.")
    if PV <= 0 or AC <= 0 or EV <= 0:
        raise ValueError("earned_value: PV, EV and AC must be above 0 at the latest period to give ratios.")
    sv, cv = EV - PV, EV - AC
    spi, cpi = EV / PV, EV / AC
    eac_cpi = bac / cpi
    eac_atyp = AC + (bac - EV)
    eac_both = AC + (bac - EV) / (cpi * spi)
    etc = eac_cpi - AC
    vac = bac - eac_cpi
    tcpi = (bac - EV) / (bac - AC) if bac != AC else float("inf")
    tcpi_eac = (bac - EV) / (eac_cpi - AC) if eac_cpi != AC else float("inf")
    rows = [
        ("pv", PV, "planned value so far"),
        ("ev", EV, "value of the work actually done"),
        ("ac", AC, "what that work cost"),
        ("sv", sv, "schedule variance: below 0 = behind"),
        ("cv", cv, "cost variance: below 0 = over budget"),
        ("spi", spi, "schedule index: below 1 = behind"),
        ("cpi", cpi, "cost index: below 1 = over budget"),
        ("eac_cpi", eac_cpi, "forecast final cost if the cost rate stays (BAC/CPI)"),
        ("eac_atypical", eac_atyp, "forecast if the rest goes to plan"),
        ("eac_cpi_spi", eac_both, "forecast if both cost and delay keep hurting"),
        ("etc", etc, "cost still to come (EAC - AC)"),
        ("vac", vac, "variance at completion: below 0 = overrun"),
        ("tcpi", tcpi, "cost index needed from now on to finish at BAC"),
        ("tcpi_eac", tcpi_eac, "cost index needed to finish at EAC"),
    ]
    values: dict[str, Any] = {
        "bac": bac, "pv": PV, "ev": EV, "ac": AC, "sv": sv, "cv": cv, "spi": spi, "cpi": cpi,
        "eac": eac_cpi, "eac_atypical": eac_atyp, "eac_cpi_spi": eac_both, "etc": etc, "vac": vac,
        "tcpi": tcpi, "tcpi_eac": tcpi_eac, "unit": unit,
    }  # fmt: skip
    tables: dict[str, pd.DataFrame] = {}
    late_en = late_id = ""
    if series:
        at = now + 1
        pd_len = int(np.flatnonzero(pv_s >= pv_s[-1] - 1e-9)[0]) + 1
        # Once all the planned work is earned, ES is the planned duration (Lipke), even if the plan
        # has flat periods after it.
        es = min(_earned_schedule(pv_s, EV), float(pd_len))
        spi_t = es / at
        ieac_t = pd_len / spi_t if spi_t > 0 else float("inf")
        rows += [
            ("es", es, "earned schedule: periods' worth of work done"),
            ("sv_t", es - at, "schedule variance in time: below 0 = behind"),
            ("spi_t", spi_t, "time-based schedule index"),
            ("ieac_t", ieac_t, "forecast total duration in periods"),
        ]
        values.update(
            es=es, sv_t=es - at, spi_t=spi_t, ieac_t=ieac_t, planned_duration=pd_len, actual_time=at
        )
        k = min(pv_s.size, ev_s.size, ac_s.size)
        per = pd.DataFrame({"period": np.arange(1, pv_s.size + 1), "pv": pv_s})
        per["ev"] = np.concatenate([ev_s[:k], np.full(pv_s.size - k, np.nan)])
        per["ac"] = np.concatenate([ac_s[:k], np.full(pv_s.size - k, np.nan)])
        with np.errstate(divide="ignore", invalid="ignore"):
            per["spi"] = per["ev"] / per["pv"]
            per["cpi"] = per["ev"] / per["ac"]
        tables["periods"] = per
        if abs(es - at) < 1e-9:
            late_en = f" By earned schedule it is on time, heading for about {num(ieac_t, 3)} {unit}."
            late_id = (
                f" Menurut jadwal hasil (earned schedule) proyek tepat waktu, menuju sekitar {num(ieac_t, 3)} "
                f"{U.render('id')}."
            )
        else:
            late_en = (
                f" By earned schedule it is {num(abs(es - at), 2)} {unit} {'behind' if es < at else 'ahead'}, "
                f"heading for about {num(ieac_t, 3)} {unit} instead of {pd_len}."
            )
            late_id = (
                f" Menurut jadwal hasil (earned schedule) proyek {'terlambat' if es < at else 'lebih cepat'} "
                f"{num(abs(es - at), 2)} {U.render('id')}, menuju sekitar {num(ieac_t, 3)} {U.render('id')}, "
                f"bukan {pd_len}."
            )
    measures = pd.DataFrame(rows, columns=["measure", "value", "reading"])
    if bac > AC:
        evm_meaning = M(
            "Every 1 spent so far bought {cpi} of planned work. To finish on budget, the rest must be done at a CPI "
            "of {tcpi}; anything above about 1.1 is rarely achieved in practice, so the budget may need to change.",
            "Setiap 1 yang dibelanjakan sejauh ini menghasilkan {cpi} pekerjaan terencana. Agar selesai sesuai "
            "anggaran, sisa pekerjaan harus dikerjakan dengan CPI {tcpi}; angka di atas sekitar 1,1 jarang tercapai, "
            "jadi anggaran mungkin perlu diubah.",
            cpi=num(cpi),
            tcpi=num(tcpi),
        )
    else:
        evm_meaning = M(
            "Every 1 spent so far bought {cpi} of planned work. The whole budget is already spent, so finishing "
            "on budget is no longer possible (TCPI has no meaning); agree a new budget based on EAC.",
            "Setiap 1 yang dibelanjakan sejauh ini menghasilkan {cpi} pekerjaan terencana. Seluruh anggaran sudah "
            "habis, jadi selesai sesuai anggaran tidak mungkin lagi (TCPI tidak bermakna); sepakati anggaran baru "
            "berdasarkan EAC.",
            cpi=num(cpi),
        )
    tables = {"measures": measures, **tables}
    time_en = "behind schedule" if spi < 1 else ("ahead of schedule" if spi > 1 else "on schedule")
    time_id = "terlambat" if spi < 1 else ("lebih cepat dari jadwal" if spi > 1 else "tepat jadwal")
    cost_en = "over budget" if cpi < 1 else ("under budget" if cpi > 1 else "on budget")
    cost_id = "melebihi anggaran" if cpi < 1 else ("di bawah anggaran" if cpi > 1 else "sesuai anggaran")
    return calc(
        name=M("Earned value management (EVM)", "Manajemen nilai hasil (EVM)"),
        key="earned_value",
        works_out=M(
            "Whether the project is on time and on budget, by comparing the work planned, the work done and what it "
            "cost, and where the final cost is heading.",
            "Apakah proyek tepat waktu dan sesuai anggaran, dengan membandingkan pekerjaan yang direncanakan, "
            "pekerjaan yang selesai dan biayanya, serta ke mana biaya akhir menuju.",
        ),
        answer=M(
            "The project is {time} (SPI {spi}) and {cost} (CPI {cpi}). At this cost rate it will end at {eac} "
            "against a budget of {bac} (VAC {vac}).{late}",
            "Proyek {time} (SPI {spi}) dan {cost} (CPI {cpi}). Dengan laju biaya ini proyek akan berakhir pada "
            "{eac} dari anggaran {bac} (VAC {vac}).{late}",
            time=Msg(time_en, time_id),
            cost=Msg(cost_en, cost_id),
            spi=num(spi),
            cpi=num(cpi),
            eac=money(eac_cpi),
            bac=money(bac),
            vac=money(vac),
            late=Msg(late_en, late_id),
        ),
        meaning=evm_meaning,
        next_step=M(
            "Find the activities behind the variance and agree corrective actions; report EAC rather than BAC to "
            "sponsors. result.plot() draws the S-curve when you give amounts for each period.",
            "Cari aktivitas penyebab selisih dan sepakati tindakan perbaikan; laporkan EAC, bukan BAC, kepada "
            "sponsor. result.plot() menggambar kurva S bila Anda memberi angka untuk setiap periode.",
        ),
        figures=[
            Figure(M("SPI", "SPI"), spi, num(spi)),
            Figure(M("CPI", "CPI"), cpi, num(cpi)),
            Figure(M("EAC", "EAC"), eac_cpi, money(eac_cpi)),
        ],
        tables=tables,
        table_titles={
            "measures": M("Earned value measures", "Ukuran nilai hasil"),
            "periods": M("Each period", "Setiap periode"),
        },
        values=values,
        warning=bool(spi < 1 or cpi < 1),
        plotter=_evm_plot if series else None,
    )


# --------------------------------------------------------------------------------------------------
# Resource loading and levelling
# --------------------------------------------------------------------------------------------------
def _loading(starts: np.ndarray, d: np.ndarray, r: np.ndarray, length: int) -> np.ndarray:
    load = np.zeros(length)
    for s, dur, use in zip(starts.astype(int), d.astype(int), r, strict=True):
        load[s : s + dur] += use
    return load


def _whole(values: np.ndarray, what: str) -> np.ndarray:
    if not np.allclose(values, np.round(values)):
        raise ValueError(f"resource_plan works in whole periods; every {what} must be a whole number.")
    return np.asarray(np.round(values), dtype=int)


def _resource_plot(result: CalcResult, ax: Any = None, **kwargs: Any) -> Any:
    plt = need_matplotlib()
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    tab = result.tables["loading"]
    ax.step(tab["period"], tab["load_before"], where="post", label="early start", color="#9ca3af")
    ax.step(tab["period"], tab["load_after"], where="post", label="levelled", color="#1d4ed8")
    if result.values.get("limit") is not None:
        ax.axhline(result.values["limit"], color="#b91c1c", linestyle="--", label="limit")
    ax.set_xlabel(f"period ({result.values['unit']})")
    ax.set_ylabel(str(result.values["resource"]))
    ax.set_title("Resource loading")
    ax.legend()
    return ax


def resource_plan(
    activities: Any,
    resource: str = "resource",
    limit: float | None = None,
    *,
    activity: str | None = None,
    predecessors: str | None = None,
    duration: str | None = None,
    unit: str = "days",
) -> CalcResult:
    """Resource loading per period, and levelling: fit the work to the people (or machines) you have.

    Parameters
    ----------
    activities : DataFrame, list of dicts or dict of columns
        Name, predecessors, ``duration`` (whole periods) and a column with the resource each activity
        needs in every period it runs (for example ``workers``).
    resource : str, default "resource"
        The name of that column.
    limit : float, optional
        The most of the resource available in one period. With a limit, activities are delayed (by
        the serial method, least float first) until the limit is never passed; the project may get
        longer. Without one, non-critical activities are moved within their float to make the loading
        as smooth as possible (Burgess's method), and the end date never moves.
    unit : str, default "days"

    Returns
    -------
    CalcResult
        ``schedule`` table (old and new start of each activity) and ``loading`` table (the resource
        used in each period before and after). ``result.plot()`` draws both profiles.

    Notes
    -----
    Both methods are heuristics, as in Meredith & Mantel ch. 9: they give a good plan, not always the
    best possible one.
    """
    func = "resource_plan"
    U, _ = unit_msgs(unit)
    df = as_frame(activities, func)
    net = build_network(df, func, activity, predecessors)
    d = _whole(numbers(df, duration or find_column(df, "duration", func) or "", func), "duration")
    if resource not in df.columns:
        raise ValueError(
            f"{func}: there is no column {resource!r}. Your columns are: {', '.join(map(str, df.columns))}."
        )
    r = numbers(df, resource, func)
    if d.sum() > 200_000:
        raise ValueError(f"{func}: the plan is too long to level (more than 200,000 periods of work).")
    p = passes(net, d.astype(float))
    es = np.round(p.es).astype(int)
    length0 = int(round(p.duration))
    before = _loading(es, d, r, max(length0, 1))
    if limit is not None:
        limit = finite_number(limit, "limit", func)
        if limit <= 0:
            raise ValueError(f"{func}: limit must be above 0.")
        if (r > limit).any():
            bad = ", ".join(net.names[i] for i in np.flatnonzero(r > limit)[:5])
            raise ValueError(
                f"{func}: {bad} alone needs more than the limit of {num(limit)}, so no plan can work."
            )
        starts = _serial_schedule(net, d, r, limit, p.total_float, p.ls)
        method_en, method_id = "levelled to the limit", "diratakan sesuai batas"
    else:
        starts = _smooth(net, d, r, es, np.round(p.ls).astype(int))
        method_en, method_id = "smoothed within float", "dihaluskan di dalam kelonggaran"
    finish = starts + d
    length = int(finish.max())
    horizon = max(length, length0, 1)
    after = _loading(starts, d, r, horizon)
    before = np.concatenate([before, np.zeros(horizon - before.size)])
    schedule = pd.DataFrame(
        {
            "activity": net.names,
            "duration": d,
            "resource": r,
            "early_start": es,
            "start": starts,
            "finish": finish,
            "shift": starts - es,
        }
    )
    loading = pd.DataFrame({"period": np.arange(1, horizon + 1), "load_before": before, "load_after": after})
    peak0, peak1 = float(before.max()), float(after.max())
    ss0, ss1 = float((before**2).sum()), float((after**2).sum())
    longer = length - length0
    return calc(
        name=M("Resource loading and levelling", "Pembebanan dan perataan sumber daya"),
        key="resource_plan",
        works_out=M(
            "How much of the resource '{res}' the plan needs in each period, and when to start activities so "
            "the need fits.",
            "Berapa banyak sumber daya '{res}' yang dibutuhkan rencana di setiap periode, dan kapan aktivitas "
            "dimulai agar kebutuhannya muat.",
            res=resource,
        ),
        answer=M(
            "Starting everything as early as possible needs up to {p0} {res} at once; {how}, the peak is {p1}. The "
            "project takes {len} {u}{longer}.",
            "Memulai semuanya sedini mungkin butuh hingga {p0} {res} sekaligus; setelah {how}, puncaknya {p1}. "
            "Proyek butuh {len} {u}{longer}.",
            p0=num(peak0),
            p1=num(peak1),
            res=resource,
            how=Msg(method_en, method_id),
            len=length,
            u=U,
            longer=Msg(
                f" ({longer} longer than without the limit)" if longer > 0 else "",
                f" ({longer} lebih lama daripada tanpa batas)" if longer > 0 else "",
            ),
        ),
        meaning=M(
            "A smoother profile means fewer people hired and released, and less overtime. The sum of squared loads "
            "fell from {s0} to {s1} (lower is smoother).",
            "Profil yang lebih rata berarti lebih sedikit orang yang direkrut lalu dilepas, dan lebih sedikit lembur. "
            "Jumlah kuadrat beban turun dari {s0} menjadi {s1} (makin kecil makin rata).",
            s0=num(ss0),
            s1=num(ss1),
        ),
        next_step=M(
            "Use the new starts in your Gantt chart (pm.gantt) and check that moved activities still suit the "
            "people involved. If the project got too long, consider more resources or pm.crash.",
            "Pakai waktu mulai baru di diagram Gantt (pm.gantt) dan pastikan aktivitas yang digeser masih cocok untuk "
            "orang yang terlibat. Jika proyek jadi terlalu lama, pertimbangkan tambahan sumber daya atau pm.crash.",
        ),
        figures=[
            Figure(M("peak before", "puncak sebelum"), peak0, num(peak0)),
            Figure(M("peak after", "puncak sesudah"), peak1, num(peak1)),
            Figure(M("length", "lama"), length, M("{x} {u}", "{x} {u}", x=length, u=U)),
        ],
        tables={"schedule": schedule, "loading": loading},
        table_titles={
            "schedule": M("Start of each activity", "Waktu mulai setiap aktivitas"),
            "loading": M("Resource used in each period", "Sumber daya terpakai di setiap periode"),
        },
        values={
            "peak_before": peak0,
            "peak_after": peak1,
            "length": length,
            "original_length": length0,
            "limit": limit,
            "resource": resource,
            "unit": unit,
            "starts": dict(zip(net.names, starts.tolist(), strict=True)),
        },  # fmt: skip
        warning=bool(longer > 0) if limit is not None else None,
        plotter=_resource_plot,
    )


def _serial_schedule(
    net: Any, d: np.ndarray, r: np.ndarray, limit: float, tf: np.ndarray, ls: np.ndarray
) -> np.ndarray:
    """Serial schedule generation: take ready activities by least late start, then least float.

    "Ready" means every predecessor is already scheduled. A heap keeps the ready activities in
    order, so each step is fast even for thousands of activities.
    """
    n = net.size
    horizon = int(d.sum()) + 1
    load = np.zeros(horizon + int(d.max()) + 1)
    start = np.full(n, -1)
    waiting = [len(net.preds[i]) for i in range(n)]
    ready = [(float(ls[i]), float(tf[i]), i) for i in range(n) if waiting[i] == 0]
    heapq.heapify(ready)
    while ready:
        i = heapq.heappop(ready)[2]
        t = max((start[p] + d[p] for p in net.preds[i]), default=0)
        while d[i] > 0 and (load[t : t + d[i]] + r[i] > limit + 1e-9).any():
            t += 1
        start[i] = t
        load[t : t + d[i]] += r[i]
        for s in net.succs[i]:
            waiting[s] -= 1
            if waiting[s] == 0:
                heapq.heappush(ready, (float(ls[s]), float(tf[s]), s))
    return start


def _smooth(
    net: Any, d: np.ndarray, r: np.ndarray, es: np.ndarray, ls: np.ndarray, sweeps: int = 3
) -> np.ndarray:
    """Burgess: move each activity (last first) to the start in its window that minimises sum of squares.

    Moving activity i (using r per period for d periods) to start t changes the sum of squares by
    2 r x (load of the others over [t, t + d)) + d r^2, so only running sums of the others' load are
    needed, not a new loading for every trial start. Ties go to the earliest start.
    """
    n = net.size
    start = es.copy()
    length = int((es + d).max())
    load = _loading(start, d, r, length)
    for _ in range(sweeps):  # a few sweeps; each one can only lower the sum of squares
        changed = False
        for i in sorted(range(n), key=lambda k: -es[k]):
            lo = int(max((start[p] + d[p] for p in net.preds[i]), default=0))
            hi = int(min((start[s] for s in net.succs[i]), default=length) - d[i])
            dur, use = int(d[i]), float(r[i])
            others = load.copy()
            others[start[i] : start[i] + dur] -= use
            run = np.concatenate([[0.0], np.cumsum(others)])
            ts = np.arange(lo, hi + 1)
            change = 2 * use * (run[ts + dur] - run[ts]) + dur * use**2
            best, best_ss = start[i], math.inf
            for t, ss in zip(ts.tolist(), change.tolist(), strict=True):
                if ss < best_ss - 1e-9:
                    best, best_ss = t, ss
            if best != start[i]:
                start[i] = best
                others[best : best + dur] += use
                load = others
                changed = True
        if not changed:
            break
    return np.asarray(start, dtype=int)


# --------------------------------------------------------------------------------------------------
# Critical chain
# --------------------------------------------------------------------------------------------------
def critical_chain(
    activities: Any,
    *,
    cut: float = 0.5,
    buffer: str = "half",
    activity: str | None = None,
    predecessors: str | None = None,
    duration: str | None = None,
    unit: str = "days",
) -> CalcResult:
    """Critical chain (Goldratt): remove hidden safety from each activity and pool it in buffers.

    Parameters
    ----------
    activities : DataFrame, list of dicts or dict of columns
        Name, predecessors and ``duration`` (the usual safe estimate).
    cut : float, default 0.5
        Share of each estimate treated as safety and removed (Goldratt suggests half).
    buffer : {"half", "ssq"}, default "half"
        Size of each buffer: half of the safety removed on the chain ("cut and paste"), or the square
        root of the sum of squares of the removed safety (Leach's "SSQ" method, smaller for long chains).
    unit : str, default "days"

    Returns
    -------
    CalcResult
        The ``activities`` table (planned and cut durations, chain membership) and the ``buffers``
        table (project buffer and one feeding buffer where a non-critical chain joins the critical chain).

    Notes
    -----
    The chain is found from precedence alone. Resource conflicts, which can make the critical chain
    differ from the critical path, are planned for 0.6.0: level resources first with
    :func:`resource_plan` if they clash.
    """
    func = "critical_chain"
    U, _ = unit_msgs(unit)
    if not 0 < float(cut) < 1:
        raise ValueError(f"{func}: cut must be between 0 and 1 (0.5 removes half of each estimate).")
    if buffer not in ("half", "ssq"):
        raise ValueError(f"{func}: buffer must be 'half' or 'ssq'; got {buffer!r}.")
    df = as_frame(activities, func)
    net = build_network(df, func, activity, predecessors)
    d = numbers(df, duration or find_column(df, "duration", func) or "", func)
    short = d * (1 - float(cut))
    safety = d - short
    p = passes(net, short)
    crit = p.critical()

    def size(idx: list[int]) -> float:
        s = safety[idx]
        return float(s.sum() / 2 if buffer == "half" else np.sqrt((s**2).sum()))

    chain_names = critical_paths(net, p, limit=1)[0]
    index = {nm: i for i, nm in enumerate(net.names)}
    chain = [index[x] for x in chain_names]
    project_buffer = size(chain)
    rows = [
        {
            "buffer": "project",
            "feeds_into": "end",
            "size": project_buffer,
            "activities": " -> ".join(chain_names),
        }
    ]
    for j in chain:
        for i in net.preds[j]:
            if crit[i]:
                continue
            # The feeding chain: longest run of non-critical activities ending at i.
            path = [i]
            k = i
            while True:
                prev = [q for q in net.preds[k] if not crit[q]]
                if not prev:
                    break
                k = max(prev, key=lambda q: p.ef[q])
                path.insert(0, k)
            rows.append(
                {
                    "buffer": "feeding",
                    "feeds_into": net.names[j],
                    "size": size(path),
                    "activities": " -> ".join(net.names[q] for q in path),
                }
            )
    buffers = pd.DataFrame(rows)
    acts = pd.DataFrame(
        {
            "activity": net.names,
            "planned_duration": d,
            "cut_duration": short,
            "safety_removed": safety,
            "on_chain": [i in chain for i in range(net.size)],
        }
    )
    chain_len = p.duration
    total = chain_len + project_buffer
    usual = passes(net, d).duration
    return calc(
        name=M("Critical chain buffers", "Penyangga rantai kritis"),
        key="critical_chain",
        works_out=M(
            "A schedule with the hidden safety taken out of each activity and pooled into shared buffers.",
            "Jadwal dengan pengaman tersembunyi dikeluarkan dari setiap aktivitas lalu dikumpulkan menjadi penyangga "
            "bersama.",
        ),
        answer=M(
            "The critical chain is {chain} ({len} {u} with cut estimates). With a project buffer of {pb} {u} the "
            "promised finish is {tot} {u}, against {usual} {u} with the usual safe estimates. {k} feeding buffer(s) "
            "protect the chain.",
            "Rantai kritisnya {chain} ({len} {u} dengan perkiraan yang dipangkas). Dengan penyangga proyek {pb} {u}, "
            "janji selesai adalah {tot} {u}, dibanding {usual} {u} dengan perkiraan aman biasa. {k} penyangga pengisi "
            "melindungi rantai.",
            chain=path_text([chain_names]),
            len=num(chain_len),
            pb=num(project_buffer),
            tot=num(total),
            usual=num(usual),
            u=U,
            k=len(rows) - 1,
        ),
        meaning=M(
            "Safety spread over every activity tends to get used up (people start late or fill the time). Pooled at "
            "the end it protects the whole project, so the plan is shorter but just as safe.",
            "Pengaman yang tersebar di tiap aktivitas cenderung habis terpakai (orang mulai terlambat atau mengisi "
            "waktu). Bila dikumpulkan di akhir, pengaman melindungi seluruh proyek, sehingga rencananya lebih pendek "
            "namun tetap aman.",
        ),
        next_step=M(
            "Track how much of each buffer is used as work goes on (a fever chart): act when a buffer is more than "
            "two-thirds used. Check resource clashes with pm.resource_plan.",
            "Pantau berapa banyak tiap penyangga terpakai selama pekerjaan berjalan (fever chart): bertindaklah bila "
            "penyangga sudah terpakai lebih dari dua pertiga. Periksa bentrokan sumber daya dengan pm.resource_plan.",
        ),
        figures=[
            Figure(M("chain", "rantai"), chain_len, M("{x} {u}", "{x} {u}", x=num(chain_len), u=U)),
            Figure(
                M("project buffer", "penyangga proyek"),
                project_buffer,
                M("{x} {u}", "{x} {u}", x=num(project_buffer), u=U),
            ),
            Figure(M("promised finish", "janji selesai"), total, M("{x} {u}", "{x} {u}", x=num(total), u=U)),
        ],
        tables={"activities": acts, "buffers": buffers},
        table_titles={
            "activities": M("Activities with safety removed", "Aktivitas setelah pengaman dibuang"),
            "buffers": M("Buffers", "Penyangga"),
        },
        values={
            "chain_length": chain_len,
            "project_buffer": project_buffer,
            "finish": total,
            "usual_length": usual,
            "chain": chain_names,
            "unit": unit,
        },
    )


# --------------------------------------------------------------------------------------------------
# Risk register
# --------------------------------------------------------------------------------------------------
_RATING_ID = {"low": "rendah", "medium": "sedang", "high": "tinggi"}


def _heat_plot(result: CalcResult, ax: Any = None, **kwargs: Any) -> Any:
    plt = need_matplotlib()
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    scale = int(result.values["scale"])
    grid = np.arange(1, scale + 1)
    score = np.outer(grid, grid)
    low, high = result.values["cuts"]
    colours = np.where(score <= low, 0, np.where(score <= high, 1, 2))
    from matplotlib.colors import ListedColormap

    ax.imshow(
        colours,
        origin="lower",
        cmap=ListedColormap(["#bbf7d0", "#fde68a", "#fca5a5"]),
        extent=(0.5, scale + 0.5, 0.5, scale + 0.5),
    )
    tab = result.tables["register"]
    for _, row in tab.iterrows():
        ax.annotate(
            str(row["risk"]),
            (row["impact_level"], row["probability_level"]),
            ha="center",
            va="center",
            fontsize=8,
        )
    ax.set_xlabel("impact")
    ax.set_ylabel("probability")
    ax.set_title("Probability-impact matrix")
    return ax


def risk_register(
    risks: Any,
    *,
    risk: str | None = None,
    probability: str = "probability",
    impact: str = "impact",
    cost: str | None = None,
    scale: int = 5,
    cuts: tuple[float, float] = (4, 12),
) -> CalcResult:
    """Risk register: score each risk by probability and impact, rate it, and add up the money at risk.

    Parameters
    ----------
    risks : DataFrame, list of dicts or dict of columns
        One row per risk with its name, probability and impact.
    probability : str, default "probability"
        Column with the chance: a level from 1 to ``scale`` or a probability between 0 and 1.
    impact : str, default "impact"
        Column with the impact level from 1 to ``scale``.
    cost : str, optional
        Column with the money impact if the risk happens (negative for an opportunity). Gives the
        expected monetary value EMV = probability x cost, summed into a contingency reserve.
    scale : int, default 5
        The number of levels (5 for a 5 x 5 matrix).
    cuts : (float, float), default (4, 12)
        Scores up to the first number are "low", up to the second "medium", above it "high".

    Returns
    -------
    CalcResult
        The ``register`` table sorted from the highest score, and the ``matrix`` table (how many risks
        fall in each cell). ``result.plot()`` draws the heat map.

    Notes
    -----
    Probabilities given between 0 and 1 are turned into levels by equal bands (on a 5-level scale:
    up to 0.2 is 1, up to 0.4 is 2, ...), and levels into probabilities for EMV by the middle of
    each band. PMBOK uses the same probability-impact matrix idea; the cut-offs are yours to choose.
    """
    func = "risk_register"
    if not isinstance(scale, int) or not 2 <= scale <= 10:
        raise ValueError(f"{func}: scale must be a whole number from 2 to 10.")
    low, high = float(cuts[0]), float(cuts[1])
    if not 0 < low < high:
        raise ValueError(f"{func}: cuts must be two numbers with 0 < low < high, for example (4, 12).")
    df = as_frame(risks, func)
    name_col = risk or find_column(df, "activity", func, required=False) or str(df.columns[0])
    for col in (name_col, probability, impact):
        if col not in df.columns:
            raise ValueError(
                f"{func}: there is no column {col!r}. Your columns are: {', '.join(map(str, df.columns))}."
            )
    p_raw = numbers(df, probability, func)
    imp = numbers(df, impact, func)
    if ((imp < 1) | (imp > scale)).any() or not np.allclose(imp, np.round(imp)):
        raise ValueError(f"{func}: impact levels must be whole numbers from 1 to {scale}.")
    if (p_raw <= 1).all() and not (p_raw == 1).all():
        p_level = np.clip(np.ceil(p_raw * scale), 1, scale)
        p_share = p_raw
    else:
        if ((p_raw < 1) | (p_raw > scale)).any() or not np.allclose(p_raw, np.round(p_raw)):
            raise ValueError(
                f"{func}: probability must be a share from 0 to 1 or a whole-number level from 1 to {scale}."
            )
        p_level = p_raw
        p_share = (p_raw - 0.5) / scale
    score = p_level * imp
    rating = np.where(score <= low, "low", np.where(score <= high, "medium", "high"))
    tab = pd.DataFrame(
        {
            "risk": df[name_col].astype(str).to_numpy(),
            "probability": p_raw,
            "probability_level": p_level,
            "impact_level": imp,
            "score": score,
            "rating": rating,
        }
    )
    values: dict[str, Any] = {"scale": scale, "cuts": (low, high)}
    figures = [
        Figure(
            M("high risks", "risiko tinggi"),
            float((rating == "high").sum()),
            str(int((rating == "high").sum())),
        )
    ]
    emv_en = emv_id = ""
    if cost is not None:
        if cost not in df.columns:
            raise ValueError(f"{func}: there is no column {cost!r}.")
        money_impact = pd.to_numeric(df[cost], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(money_impact).all():
            raise ValueError(f"{func}: every value in {cost!r} must be a number.")
        tab["cost"] = money_impact
        tab["emv"] = p_share * money_impact
        total = float(tab["emv"].sum())
        values["emv_total"] = total
        figures.append(Figure(M("total EMV", "total EMV"), total, money(total)))
        emv_en = f" The expected monetary value of all risks is {money(total)}, a sensible starting contingency reserve."
        emv_id = f" Nilai uang harapan (EMV) semua risiko {money(total)}, titik awal yang wajar untuk cadangan kontinjensi."
    tab = tab.sort_values("score", ascending=False, kind="stable").reset_index(drop=True)
    counts = pd.crosstab(
        pd.Categorical(tab["probability_level"].astype(int), categories=range(scale, 0, -1)),
        pd.Categorical(tab["impact_level"].astype(int), categories=range(1, scale + 1)),
        dropna=False,
    )
    counts.index.name = "probability"
    matrix = counts.reset_index()
    matrix.columns = ["probability"] + [f"impact_{c}" for c in range(1, scale + 1)]
    n_high = int((rating == "high").sum())
    top = tab.iloc[0]
    values.update(
        high=n_high, medium=int((rating == "medium").sum()), low=int((rating == "low").sum()), top=top["risk"]
    )
    return calc(
        name=M("Risk register", "Daftar risiko"),
        key="risk_register",
        works_out=M(
            "Which risks matter most, by scoring probability times impact on a {s} x {s} matrix.",
            "Risiko mana yang paling penting, dengan skor peluang dikali dampak pada matriks {s} x {s}.",
            s=scale,
        ),
        answer=M(
            "{h} risk(s) rate high, {m} medium and {l} low. The top risk is {top} (score {sc}).{emv}",
            "{h} risiko tergolong tinggi, {m} sedang dan {l} rendah. Risiko teratas adalah {top} (skor {sc}).{emv}",
            h=n_high,
            m=values["medium"],
            l=values["low"],
            top=top["risk"],
            sc=num(float(top["score"])),
            emv=Msg(emv_en, emv_id),
        ),
        meaning=M(
            "High risks need an owner and a response plan now (avoid, reduce, transfer or accept); medium ones "
            "need watching; low ones can be accepted and reviewed now and then.",
            "Risiko tinggi perlu pemilik dan rencana respons sekarang (hindari, kurangi, alihkan atau terima); risiko "
            "sedang perlu dipantau; risiko rendah boleh diterima dan ditinjau sesekali.",
        ),
        next_step=M(
            "Give each high risk an owner and a response, then score it again after the response. Simulate how risks "
            "move the finish date with pm.schedule_risk. result.plot() draws the heat map.",
            "Tetapkan pemilik dan respons untuk setiap risiko tinggi, lalu nilai ulang setelah respons. Simulasikan "
            "dampak risiko pada tanggal selesai dengan pm.schedule_risk. result.plot() menggambar peta panas.",
        ),
        figures=figures,
        tables={"register": tab, "matrix": matrix},
        table_titles={
            "register": M("Risks from highest score", "Risiko dari skor tertinggi"),
            "matrix": M("Number of risks in each cell", "Jumlah risiko di setiap sel"),
        },
        values=values,
        warning=n_high > 0,
        plotter=_heat_plot,
    )


# --------------------------------------------------------------------------------------------------
# Project selection
# --------------------------------------------------------------------------------------------------
def _flows(cash_flows: Any, name: str = "cash_flows") -> np.ndarray:
    arr = np.asarray(cash_flows, dtype=float).ravel()
    if arr.size < 2:
        raise ValueError(f"{name} needs at least two amounts: the investment now (year 0) and later returns.")
    if arr.size > 1000:
        raise ValueError(f"{name}: at most 1,000 periods.")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name}: every amount must be a number.")
    return arr


def _check_rate(rate: float) -> float:
    rate = float(rate)
    if not -1 < rate < 10 or not math.isfinite(rate):
        raise ValueError("rate must be a yearly rate as a share, for example 0.08 for 8%.")
    return rate


def npv(rate: float, cash_flows: Any) -> float:
    """Net present value: today's value of the cash flows, the first one now (period 0).

    Matches ``numpy_financial.npv`` and Excel's ``=NPV(rate, values from year 1) + year 0``.

    >>> round(npv(0.08, [-40_000, 5_000, 8_000, 12_000, 30_000]), 5)
    3065.22267
    """
    r = _check_rate(rate)
    cf = _flows(cash_flows)
    return float(np.sum(cf / (1 + r) ** np.arange(cf.size)))


def irr(cash_flows: Any) -> float:
    """Internal rate of return: the rate at which NPV is 0. NaN when there is none (or no sign change).

    When the cash flows change sign more than once there can be several rates; the one closest to
    0 is returned, as ``numpy_financial.irr`` does.

    >>> round(irr([-100, 39, 59, 55, 20]), 8)
    0.28094842
    """
    cf = _flows(cash_flows)
    if not ((cf > 0).any() and (cf < 0).any()):
        return float("nan")
    # Roots of the polynomial in v = 1 / (1 + r).
    periods = np.arange(cf.size)

    def f(x: float) -> float:
        return float(np.sum(cf / (1 + x) ** periods))

    roots = np.roots(cf[::-1])
    real = roots[np.isclose(roots.imag, 0, atol=1e-10)].real
    rates = 1 / real[real > 0] - 1
    rates = rates[rates > -1]
    if rates.size == 0:
        # Very long cash flows can make the polynomial roots inaccurate (a real root then looks
        # slightly complex). Fall back to scanning for a sign change of NPV and solving there.
        grid = np.concatenate([np.linspace(-0.99, 0, 100, endpoint=False), np.geomspace(1e-6, 9.99, 400)])
        vals = np.array([f(x) for x in grid])
        cross = np.flatnonzero(np.sign(vals[:-1]) * np.sign(vals[1:]) <= 0)
        if cross.size == 0:
            return float("nan")
        found = [float(optimize.brentq(f, grid[k], grid[k + 1], xtol=1e-14)) for k in cross]
        return min(found, key=abs)
    best = float(rates[np.argmin(np.abs(rates))])
    # Polish with a root finder for full accuracy.
    lo, hi = best - 1e-4, best + 1e-4
    if f(lo) * f(hi) < 0:
        best = float(optimize.brentq(f, lo, hi, xtol=1e-14))
    return best


def _payback(cf: np.ndarray) -> float:
    """Periods until the running total turns non-negative (with linear interpolation); inf if never."""
    run = np.cumsum(cf)
    if run[0] >= 0:
        return 0.0
    hit = np.flatnonzero(run >= 0)
    if hit.size == 0:
        return float("inf")
    k = int(hit[0])
    return float(k - 1 + (-run[k - 1]) / cf[k])


def _weights(weights: Any, criteria: list[str]) -> np.ndarray:
    if (
        hasattr(weights, "values")
        and isinstance(getattr(weights, "values", None), dict)
        and "weights" in weights.values
    ):
        weights = weights.values["weights"]
    elif hasattr(weights, "weights"):
        weights = weights.weights
    if isinstance(weights, pd.Series):
        weights = {str(k): v for k, v in weights.items()}
    if isinstance(weights, dict):
        missing = [c for c in criteria if c not in weights]
        if missing:
            raise ValueError(f"compare_projects: no weight for {', '.join(missing)}.")
        w = np.array([float(weights[c]) for c in criteria])
    else:
        w = np.asarray(weights, dtype=float).ravel()
        if w.size != len(criteria):
            raise ValueError(f"compare_projects: give one weight per criterion ({len(criteria)}).")
    if (w < 0).any() or w.sum() <= 0:
        raise ValueError("compare_projects: weights must be 0 or more and not all 0.")
    return np.asarray(w / w.sum(), dtype=float)


def compare_projects(
    cash_flows: Any,
    rate: float = 0.1,
    *,
    scores: Any = None,
    weights: Any = None,
) -> CalcResult:
    """Project selection: compare projects by NPV, IRR, payback and profitability index, and optionally
    by a weighted scoring model.

    Parameters
    ----------
    cash_flows : DataFrame or dict of lists
        One column (or key) per project, one row per year, starting with year 0 (the investment, as a
        negative number).
    rate : float, default 0.1
        Discount rate (cost of capital) as a share: 0.1 is 10%.
    scores : DataFrame, optional
        Non-money criteria: one row per project (index = project names, or a ``project`` column) and one
        column per criterion, higher = better (for example 1 to 10).
    weights : dict, list or result of ``pm.ahp``, optional
        Weight of each criterion. A result from ``pm.ahp`` (AHP pairwise comparisons) works directly.

    Returns
    -------
    CalcResult
        The ``projects`` table (NPV, IRR, payback, discounted payback, profitability index, rank) and,
        with scores, the ``scoring`` table.

    Notes
    -----
    NPV and IRR match ``numpy_financial`` (and Excel); payback is interpolated within the year it
    is reached. Profitability index = present value of later cash flows / the year-0 investment.
    When NPV and IRR rank projects differently (common for projects of different size), NPV is the
    better guide to added value (Brealey, Myers & Allen ch. 5).
    """
    if isinstance(cash_flows, pd.DataFrame):
        # Projects of different lengths leave empty cells at the bottom of a table: drop those.
        table = {}
        for c in cash_flows.columns:
            col = pd.to_numeric(cash_flows[c], errors="coerce")
            last = col.last_valid_index()
            table[str(c)] = (
                col.loc[:last].to_numpy(dtype=float) if last is not None else col.to_numpy(dtype=float)
            )
    elif isinstance(cash_flows, dict):
        table = {str(k): np.asarray(v, dtype=float) for k, v in cash_flows.items()}
    else:
        raise TypeError(
            "compare_projects needs a table or a dict: one column of yearly cash flows per project."
        )
    if not table:
        raise ValueError("compare_projects needs at least one project.")
    r = _check_rate(rate)
    rows = []
    for name, cf in table.items():
        cf = _flows(cf, f"cash flows of {name}")
        disc = cf / (1 + r) ** np.arange(cf.size)
        invest = -cf[0] if cf[0] < 0 else float("nan")
        rows.append(
            {
                "project": name,
                "npv": float(disc.sum()),
                "irr": irr(cf),
                "payback": _payback(cf),
                "discounted_payback": _payback(disc),
                "profitability_index": float(disc[1:].sum() / invest) if invest == invest else float("nan"),
            }
        )
    proj = pd.DataFrame(rows)
    proj["rank"] = proj["npv"].rank(ascending=False, method="min").astype(int)
    proj = proj.sort_values("rank", kind="stable").reset_index(drop=True)
    best = proj.iloc[0]
    values: dict[str, Any] = {
        "rate": r,
        "best": best["project"],
        "npv": dict(zip(proj["project"], proj["npv"], strict=True)),
    }
    tables = {"projects": proj}
    score_en = score_id = ""
    if scores is not None:
        sc = scores.copy() if isinstance(scores, pd.DataFrame) else pd.DataFrame(scores)
        if "project" in sc.columns:
            sc = sc.set_index("project")
        sc.index = sc.index.astype(str)
        criteria = [str(c) for c in sc.columns]
        if weights is None:
            raise ValueError(
                "compare_projects: give weights for the scores (a dict, a list, or a pm.ahp result)."
            )
        w = _weights(weights, criteria)
        vals = sc.apply(pd.to_numeric, errors="coerce")
        if vals.isna().any().any():
            raise ValueError("compare_projects: every score must be a number.")
        scoring = vals.copy()
        scoring["weighted_score"] = vals.to_numpy() @ w
        scoring = scoring.sort_values("weighted_score", ascending=False).reset_index(names="project")
        tables["scoring"] = scoring
        values["weights"] = dict(zip(criteria, w.tolist(), strict=True))
        values["best_score"] = scoring.iloc[0]["project"]
        score_en = f" On the weighted scores, {scoring.iloc[0]['project']} comes first ({num(float(scoring.iloc[0]['weighted_score']))})."
        score_id = f" Berdasarkan skor tertimbang, {scoring.iloc[0]['project']} berada di urutan pertama ({num(float(scoring.iloc[0]['weighted_score']))})."
    positive = proj[proj["npv"] > 0]
    irr_txt = pct(float(best["irr"])) if best["irr"] == best["irr"] else "n/a"
    return calc(
        name=M("Project selection", "Pemilihan proyek"),
        key="compare_projects",
        works_out=M(
            "Which project adds the most value, by discounting future cash at {r} a year, plus payback and other "
            "measures.",
            "Proyek mana yang menambah nilai paling besar, dengan mendiskonto kas masa depan sebesar {r} per tahun, "
            "ditambah periode pengembalian dan ukuran lain.",
            r=pct(r),
        ),
        answer=M(
            "{best} has the highest NPV, {npv} (IRR {irr}, payback {pb} years). {k} of {n} project(s) have a "
            "positive NPV.{score}",
            "{best} punya NPV tertinggi, {npv} (IRR {irr}, pengembalian {pb} tahun). {k} dari {n} proyek ber-NPV "
            "positif.{score}",
            best=best["project"],
            npv=money(float(best["npv"])),
            irr=irr_txt,
            pb=num(float(best["payback"])),
            k=len(positive),
            n=len(proj),
            score=Msg(score_en, score_id),
        ),
        meaning=M(
            "A positive NPV means the project earns more than the {r} your money could earn elsewhere; IRR is the "
            "rate at which it would just break even. Payback ignores everything after the money comes back, so use "
            "it only as a check on risk.",
            "NPV positif berarti proyek menghasilkan lebih dari {r} yang bisa didapat uang Anda di tempat lain; IRR "
            "adalah tingkat bunga ketika proyek tepat impas. Periode pengembalian mengabaikan semua setelah uang "
            "kembali, jadi pakai hanya untuk memeriksa risiko.",
            r=pct(r),
        ),
        next_step=M(
            "Try a higher and lower rate to see whether the choice changes. For strategic criteria, weigh them with "
            "pm.ahp and pass the result as weights=. Simulate uncertain cash flows with pm.monte_carlo.",
            "Coba tingkat diskonto lebih tinggi dan lebih rendah untuk melihat apakah pilihannya berubah. Untuk "
            "kriteria strategis, beri bobot dengan pm.ahp dan berikan hasilnya sebagai weights=. Simulasikan kas yang "
            "tidak pasti dengan pm.monte_carlo.",
        ),
        figures=[Figure(M("best NPV", "NPV terbaik"), float(best["npv"]), money(float(best["npv"])))],
        tables=tables,
        table_titles={
            "projects": M("Money measures for each project", "Ukuran keuangan setiap proyek"),
            "scoring": M("Weighted scoring model", "Model skor tertimbang"),
        },
        values=values,
        warning=len(positive) == 0,
    )


# --------------------------------------------------------------------------------------------------
# Parametric cost estimate
# --------------------------------------------------------------------------------------------------
def cost_estimate(
    data: Any,
    cost: str,
    size: str,
    new_size: float,
    *,
    level: float = 0.8,
) -> CalcResult:
    """Parametric cost estimate: learn cost = a x size^b from past projects and estimate a new one.

    Parameters
    ----------
    data : DataFrame
        Past projects, one per row.
    cost : str
        Column with each project's final cost.
    size : str
        Column with the size driver (floor area, lines of code, tonnes, kilometres ...).
    new_size : float
        The size of the new project.
    level : float, default 0.8
        Level of the prediction interval (0.8 gives the P10-P90 range often used in cost estimating).

    Returns
    -------
    CalcResult
        ``values`` has ``estimate`` (the median estimate), ``mean_estimate`` (with Duan's smearing),
        ``low``, ``high``, ``a``, ``b`` and ``r_squared``.

    Notes
    -----
    Fits log(cost) = log(a) + b log(size) by least squares (R: ``lm(log(cost) ~ log(size))``), then
    turns the prediction interval back from logs. b below 1 means economies of scale. Learning
    curves (cost falling with each unit built) are in ``pm.learning_curve``.
    """
    func = "cost_estimate"
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"{func} needs a table of past projects (a pandas DataFrame).")
    for col in (cost, size):
        if col not in data.columns:
            raise ValueError(
                f"{func}: there is no column {col!r}. Your columns are: {', '.join(map(str, data.columns))}."
            )
    if cost == size:
        raise ValueError(f"{func}: cost and size must be two different columns.")
    if not 0 < float(level) < 1:
        raise ValueError(f"{func}: level must be between 0 and 1, for example 0.8.")
    sub = data[[cost, size]].apply(pd.to_numeric, errors="coerce").dropna()
    if (sub <= 0).any().any():
        raise ValueError(f"{func}: costs and sizes must be above 0 (logarithms are used).")
    if len(sub) < 4:
        raise ValueError(f"{func} needs at least 4 past projects with both cost and size.")
    new_size = finite_number(new_size, "new_size", func)
    if not new_size > 0:
        raise ValueError(f"{func}: new_size must be above 0.")
    import statsmodels.api as sm

    x = np.log(sub[size].to_numpy(dtype=float))
    y = np.log(sub[cost].to_numpy(dtype=float))
    if np.ptp(x) == 0:
        raise ValueError(f"{func}: the past projects all have the same size, so no link can be learned.")
    fit = sm.OLS(y, sm.add_constant(x)).fit()
    pred = fit.get_prediction(np.array([[1.0, math.log(new_size)]])).summary_frame(alpha=1 - float(level))
    centre = float(math.exp(pred["mean"].iloc[0]))
    low, high = float(math.exp(pred["obs_ci_lower"].iloc[0])), float(math.exp(pred["obs_ci_upper"].iloc[0]))
    smear = float(np.mean(np.exp(fit.resid)))
    a, b = float(math.exp(fit.params[0])), float(fit.params[1])
    outside = not (x.min() <= math.log(new_size) <= x.max())
    table = pd.DataFrame(
        {
            "measure": ["a", "b", "r_squared", "estimate", "low", "high"],
            "value": [a, b, fit.rsquared, centre, low, high],
        }
    )
    scale_en = (
        "economies of scale (bigger projects cost less per unit)"
        if b < 1
        else "diseconomies of scale (bigger projects cost more per unit)"
    )
    scale_id = (
        "skala ekonomis (proyek lebih besar lebih murah per unit)"
        if b < 1
        else "skala tidak ekonomis (proyek lebih besar lebih mahal per unit)"
    )
    return calc(
        name=M("Parametric cost estimate", "Perkiraan biaya parametrik"),
        key="cost_estimate",
        works_out=M(
            "A cost estimate for a new project from how cost grew with size in {n} past projects.",
            "Perkiraan biaya proyek baru dari cara biaya tumbuh menurut ukuran pada {n} proyek terdahulu.",
            n=len(sub),
        ),
        answer=M(
            "For a size of {s}, the estimate is {est}; the {lv} prediction range is {lo} to {hi}.",
            "Untuk ukuran {s}, perkiraannya {est}; rentang prediksi {lv} adalah {lo} sampai {hi}.",
            s=num(new_size),
            est=money(centre),
            lv=pct(float(level), 0),
            lo=money(low),
            hi=money(high),
        ),
        meaning=M(
            "Cost grows as size to the power {b}: {scale}. The fit explains {r2} of the differences in (log) cost. "
            "{out}",
            "Biaya tumbuh sebanding ukuran pangkat {b}: {scale}. Model menjelaskan {r2} perbedaan biaya (log). {out}",
            b=num(b),
            scale=Msg(scale_en, scale_id),
            r2=pct(float(fit.rsquared)),
            out=Msg(
                "The new size is outside the past range, so treat the estimate with extra care."
                if outside
                else "",
                "Ukuran baru berada di luar rentang data lama, jadi pakai perkiraan ini dengan sangat hati-hati."
                if outside
                else "",
            ),
        ),
        next_step=M(
            "Budget near the upper end if overruns are costly, and adjust for inflation and location. If unit costs "
            "fall as a team repeats work, add pm.learning_curve; simulate cost risk with pm.schedule_risk.",
            "Anggarkan mendekati batas atas bila pembengkakan biaya mahal akibatnya, dan sesuaikan dengan inflasi dan "
            "lokasi. Bila biaya per unit turun karena tim mengulang pekerjaan, tambahkan pm.learning_curve; "
            "simulasikan risiko biaya dengan pm.schedule_risk.",
        ),
        figures=[
            Figure(M("estimate", "perkiraan"), centre, money(centre)),
            Figure(M("range", "rentang"), None, f"{money(low)} - {money(high)}"),
        ],
        tables={"model": table},
        table_titles={"model": M("Cost model and estimate", "Model biaya dan perkiraan")},
        values={
            "estimate": centre,
            "mean_estimate": centre * smear,
            "low": low,
            "high": high,
            "a": a,
            "b": b,
            "r_squared": float(fit.rsquared),
            "level": float(level),
            "outside_range": outside,
        },  # fmt: skip
        warning=True if outside else None,
    )


def _crit_index_check() -> None:  # pragma: no cover - kept for readers: the normal quantile used in texts
    stats.norm.ppf(0.8)
