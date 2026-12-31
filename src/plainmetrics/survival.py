"""Survival (time-to-event) analysis that explains itself.

- :func:`kaplan_meier`: survival curves, median survival with confidence
  intervals, and the log-rank test between groups (R: ``survival::survfit``,
  ``survdiff``).
- :func:`logrank`: the log-rank test (or the Peto-Peto version with ``rho=1``).
- :func:`cox`: a Cox proportional hazards model, read as hazard ratios, with
  the proportional-hazards check (R: ``coxph``, ``cox.zph``). A Cox model fit
  with statsmodels (``smf.phreg``) can also go straight into
  :func:`plainmetrics.explain`.
- :func:`proportional_hazards`: the Grambsch-Therneau check that each
  hazard ratio stays the same over time (R: ``cox.zph``, survival 3.x).
- :func:`survival_regression`: parametric models (Weibull, exponential,
  log-normal, log-logistic), read as time ratios (R: ``survreg``).

Only numpy, scipy, pandas and statsmodels are used, so nothing extra needs to
be installed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats

from ._compat import check_alpha
from ._estimate import EstimateReport, bi_result, ci_level, coef, need_columns, need_frame
from ._result import Report, Result, format_number, p_phrase

# ---------------------------------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------------------------------


def _time_event(data, time, event, func, positive=False):
    need_frame(data, func)
    need_columns(data, [time, event], func)
    t = pd.to_numeric(data[time], errors="coerce")
    e = data[event]
    if e.dtype == bool:
        e = e.astype(int)
    raw = e
    e = pd.to_numeric(e, errors="coerce")
    words = raw[e.isna() & raw.notna()]
    if len(words):
        raise ValueError(
            f"{func}(): '{event}' must be numbers: 1 when the event happened and 0 when the case was censored; it "
            f"has text such as {list(pd.unique(words))[:3]}. Recode it, for example df['{event}'] = "
            f"(df['{event}'] == 'yes').astype(int)."
        )
    bad = sorted(set(pd.unique(e.dropna())) - {0, 1})
    if bad:
        raise ValueError(
            f"{func}(): '{event}' must be 1 when the event happened (for example death or quitting) and 0 "
            f"when the case was censored (still event-free when last seen); it also has {bad[:5]}."
        )
    if (t.dropna() < 0).any():
        raise ValueError(f"{func}(): '{time}' has negative times. Times must be 0 or more.")
    if positive and (t.dropna() <= 0).any():
        raise ValueError(
            f"{func}(): '{time}' has times of 0. Parametric survival models take the log of time, so every "
            "time must be above 0. Add a small amount (for example half a day) or drop those rows."
        )
    return t, e


# ---------------------------------------------------------------------------------------------------
# Kaplan-Meier
# ---------------------------------------------------------------------------------------------------


def _km_table(t: np.ndarray, e: np.ndarray, z: float, conf_type: str) -> pd.DataFrame:
    """Kaplan-Meier estimate at each distinct time, as R's survfit computes it."""
    times = np.unique(t)
    n_risk = np.array([(t >= u).sum() for u in times], dtype=float)
    d = np.array([((t == u) & (e == 1)).sum() for u in times], dtype=float)
    c = np.array([((t == u) & (e == 0)).sum() for u in times], dtype=float)
    surv = np.cumprod(1 - d / n_risk)
    with np.errstate(divide="ignore", invalid="ignore"):
        inc = np.where(n_risk > d, d / (n_risk * (n_risk - d)), np.inf)
    gw = np.cumsum(np.where(d > 0, inc, 0.0))  # Greenwood sum: variance of log S
    se_log = np.sqrt(gw)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if conf_type == "log":
            low = surv * np.exp(-z * se_log)
            high = np.minimum(1.0, surv * np.exp(z * se_log))
        elif conf_type == "log-log":
            lls = np.log(-np.log(surv))
            se_ll = se_log / np.abs(np.log(surv))
            low = np.exp(-np.exp(lls + z * se_ll))
            high = np.exp(-np.exp(lls - z * se_ll))
        else:  # plain
            se = surv * se_log
            low = np.maximum(0.0, surv - z * se)
            high = np.minimum(1.0, surv + z * se)
    bad = (surv <= 0) | ~np.isfinite(se_log)
    low = np.where(bad, np.nan, low)
    high = np.where(bad, np.nan, high)
    with np.errstate(invalid="ignore"):
        std_err = np.where(bad, np.nan, surv * np.where(np.isfinite(se_log), se_log, 0.0))
    return pd.DataFrame(
        {
            "time": times,
            "n_risk": n_risk.astype(int),
            "events": d.astype(int),
            "censored": c.astype(int),
            "survival": surv,
            "std_err": std_err,
            "low": low,
            "high": high,
        }
    )


def _first_below(times: np.ndarray, s: np.ndarray, p: float = 0.5) -> float:
    """R's rule for a survival quantile: the first time the curve reaches p or less;
    if the curve sits exactly on p, the midpoint to the next time it drops."""
    tol = math.sqrt(np.finfo(float).eps)
    ok = np.isfinite(s)
    times, s = times[ok], s[ok]
    below = np.where(s <= p + tol)[0]
    if below.size == 0:
        return float("nan")
    i = below[0]
    if abs(s[i] - p) < tol:
        after = np.where(s < p - tol)[0]
        if after.size:
            return float((times[i] + times[after[0]]) / 2)
        return float(times[i])
    return float(times[i])


def _median_row(tab: pd.DataFrame) -> dict[str, float]:
    ev = tab[(tab.events > 0) | (tab.index == tab.index[-1])]
    tm = ev.time.to_numpy()
    return {
        "median": _first_below(tm, ev.survival.to_numpy()),
        "low": _first_below(tm, ev.low.to_numpy()),
        "high": _first_below(tm, ev.high.to_numpy()),
    }


def logrank(data, time: str, event: str, group: str, rho: float = 0.0, alpha: float = 0.05) -> Result:
    """Log-rank test: do the groups have the same survival curve?

    Parameters
    ----------
    data : DataFrame
    time, event : str
        Columns with the follow-up time and the event flag (1 = event, 0 = censored).
    group : str
        Column that names each row's group.
    rho : float, default 0
        0 gives the log-rank test (Mantel-Haenszel). 1 gives the Peto-Peto
        modification of the Wilcoxon test, which weighs early differences more.
        Same as ``rho`` in R's ``survdiff``.
    alpha : float, default 0.05

    Returns
    -------
    Result
        ``details["table"]`` has the observed and expected events per group.
    """
    alpha = check_alpha(alpha)
    t, e = _time_event(data, time, event, "logrank")
    need_columns(data, [group], "logrank")
    frame = pd.DataFrame({"t": t, "e": e, "g": data[group]}).dropna()
    groups = sorted(pd.unique(frame.g), key=str)
    if len(groups) < 2:
        raise ValueError(f"logrank(): '{group}' has only one group; the test needs two or more.")
    tt, ee = frame.t.to_numpy(float), frame.e.to_numpy(float)
    gg = frame.g.to_numpy()
    k = len(groups)
    obs = np.zeros(k)
    exp_ = np.zeros(k)
    var = np.zeros((k, k))
    if rho:
        pooled = _km_table(tt, ee, 1.96, "log")
        s_minus = dict(zip(pooled.time, np.r_[1.0, pooled.survival.to_numpy()[:-1]], strict=False))
    for u in np.unique(tt[ee == 1]):
        at = tt >= u
        n = at.sum()
        dd = ((tt == u) & (ee == 1)).sum()
        ng = np.array([(at & (gg == g)).sum() for g in groups], dtype=float)
        dg = np.array([((tt == u) & (ee == 1) & (gg == g)).sum() for g in groups], dtype=float)
        w = s_minus[u] ** rho if rho else 1.0
        obs += w * dg
        exp_ += w * dd * ng / n
        if n > 1:
            f = dd * (n - dd) / (n - 1) / n
            var += w**2 * f * (np.diag(ng) - np.outer(ng, ng) / n)
    diff = (obs - exp_)[:-1]
    v = var[:-1, :-1]
    stat = float(diff @ np.linalg.solve(v, diff))
    df = k - 1
    p = float(stats.chi2.sf(stat, df))
    table = pd.DataFrame(
        {
            "group": [str(g) for g in groups],
            "n": [int((gg == g).sum()) for g in groups],
            "observed": obs,
            "expected": exp_,
        }
    )
    worst = table.assign(ratio=table.observed / table.expected).sort_values("ratio")
    best_g, worst_g = worst.group.iloc[0], worst.group.iloc[-1]
    name = ("Log-rank test (survival curves)", "Uji log-rank (kurva survival)")
    if rho:
        name = ("Peto-Peto test (survival curves)", "Uji Peto-Peto (kurva survival)")
    problem = p < alpha
    if problem:
        verdict = (
            f"The groups do not survive alike ({p_phrase(p)}, below {alpha:g}). Group {worst_g} has the most "
            f"events for its size and group {best_g} the fewest.",
            f"Kelompok-kelompok tidak bertahan dengan cara yang sama ({p_phrase(p)}, di bawah {alpha:g}). "
            f"Kelompok {worst_g} punya kejadian terbanyak untuk ukurannya dan kelompok {best_g} paling sedikit.",
        )
        meaning = (
            "The time until the event differs between the groups, more than chance alone would explain. The test "
            "does not say why: other differences between the groups could be the cause.",
            "Waktu sampai kejadian berbeda antarkelompok, lebih dari yang bisa dijelaskan oleh kebetulan. Uji ini "
            "tidak menjelaskan sebabnya: perbedaan lain antarkelompok bisa menjadi penyebabnya.",
        )
        nxt = (
            "Plot the curves with report.plot(). To allow for other differences between groups, fit a Cox model "
            f"with pm.cox('{group} + age', data, time='{time}', event='{event}') (swap age for your own "
            "variables).",
            "Gambar kurvanya dengan report.plot(). Untuk memperhitungkan perbedaan lain antarkelompok, estimasi "
            f"model Cox dengan pm.cox('{group} + age', data, time='{time}', event='{event}') (ganti age "
            "dengan variabel Anda).",
        )
    else:
        verdict = (
            f"No clear difference between the groups' survival ({p_phrase(p)}, not below {alpha:g}).",
            f"Tidak ada perbedaan survival yang jelas antarkelompok ({p_phrase(p)}, tidak di bawah {alpha:g}).",
        )
        meaning = (
            "The data do not show that one group reaches the event sooner. That is not proof that the groups are "
            "the same; with few events the test can miss a real difference.",
            "Data tidak menunjukkan bahwa satu kelompok mengalami kejadian lebih cepat. Itu bukan bukti bahwa "
            "kelompoknya sama; dengan sedikit kejadian, uji ini bisa melewatkan perbedaan yang nyata.",
        )
        nxt = (
            "Look at the curves with report.plot(). If they cross, the log-rank test can miss a difference; try "
            "rho=1, which weighs early times more.",
            "Lihat kurvanya dengan report.plot(). Jika kurvanya bersilangan, uji log-rank bisa melewatkan "
            "perbedaan; coba rho=1, yang memberi bobot lebih pada waktu awal.",
        )
    return bi_result(
        test=name,
        key="logrank",
        checks=(
            "Whether the groups have the same survival curve, by comparing the events seen in each group with "
            "the events expected if the groups were alike.",
            "Apakah kelompok-kelompok memiliki kurva survival yang sama, dengan membandingkan kejadian yang "
            "teramati di tiap kelompok dengan kejadian yang diharapkan jika kelompoknya sama.",
        ),
        statistic=stat,
        p_value=p,
        alpha=alpha,
        problem=problem,
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        outcome="differ" if problem else "same",
        statistic_name="chi-squared",
        details={"df": df, "rho": rho, "table": table.to_dict(orient="records"), "nobs": int(len(tt))},
    )


def kaplan_meier(
    data,
    time: str,
    event: str,
    group: str | None = None,
    alpha: float = 0.05,
    conf_type: str = "log",
    at: list[float] | None = None,
) -> EstimateReport:
    """Kaplan-Meier survival curves, median survival and (with groups) the log-rank test.

    Parameters
    ----------
    data : DataFrame
    time : str
        Column with the time each case was followed (until the event or until
        last seen).
    event : str
        Column with 1 if the event happened, 0 if the case was censored.
    group : str, optional
        Column with groups to compare.
    alpha : float, default 0.05
        Confidence intervals use ``1 - alpha``.
    conf_type : {"log", "log-log", "plain"}, default "log"
        How the confidence interval is built, as in R's ``survfit`` (whose
        default is also "log").
    at : list of float, optional
        Times at which to report the survival (for example ``[12, 24]`` for 1
        and 2 years in months).

    Returns
    -------
    EstimateReport
        ``.tables["survival"]`` is the full life table, ``.tables["medians"]``
        the median survival per group, ``.tables["at"]`` the survival at the
        times you asked for. ``report.plot()`` draws the curves (needs
        matplotlib).

    Notes
    -----
    Matches R's ``survfit(Surv(time, event) ~ group, conf.type = "log")``,
    Greenwood standard errors, R's rule for medians, and ``survdiff``.
    """
    alpha = check_alpha(alpha)
    if conf_type not in ("log", "log-log", "plain"):
        raise ValueError("conf_type must be 'log', 'log-log' or 'plain'.")
    t, e = _time_event(data, time, event, "kaplan_meier")
    g = data[group] if group is not None else pd.Series("all", index=data.index)
    if group is not None:
        need_columns(data, [group], "kaplan_meier")
    frame = pd.DataFrame({"t": t, "e": e, "g": g}).dropna()
    dropped = len(data) - len(frame)
    if frame.empty:
        raise ValueError("kaplan_meier(): no rows are left after dropping missing times, events or groups.")
    z = stats.norm.ppf(1 - alpha / 2)
    tabs: list[pd.DataFrame] = []
    meds: list[dict[str, Any]] = []
    ats: list[dict[str, Any]] = []
    for name, sub in frame.groupby("g", sort=True):
        tab = _km_table(sub.t.to_numpy(float), sub.e.to_numpy(float), z, conf_type)
        tab.insert(0, "group", str(name))
        tabs.append(tab)
        m = _median_row(tab)
        meds.append(
            {
                "group": str(name),
                "n": len(sub),
                "events": int(sub.e.sum()),
                "median": m["median"],
                "low": m["low"],
                "high": m["high"],
            }
        )
        for when in at or []:
            row = tab[tab.time <= when]
            s, lo, hi = (1.0, 1.0, 1.0) if row.empty else tuple(row[["survival", "low", "high"]].iloc[-1])
            ats.append({"group": str(name), "time": when, "survival": s, "low": lo, "high": hi})
    life = pd.concat(tabs, ignore_index=True)
    medians = pd.DataFrame(meds)
    level = ci_level(alpha)
    unit = time
    fit_en: list[str] = []
    fit_id: list[str] = []
    coefs: list = []
    for row in meds:
        who = "" if group is None else f"In group {row['group']}, "
        who_id = "" if group is None else f"Pada kelompok {row['group']}, "
        if math.isnan(row["median"]):
            fit_en.append(
                f"{who}half of the {row['n']} cases had not had the event by the end of follow-up, so the median "
                "survival time is not reached yet."
            )
            fit_id.append(
                f"{who_id}separuh dari {row['n']} kasus belum mengalami kejadian sampai akhir pengamatan, jadi "
                "median waktu survival belum tercapai."
            )
        else:
            hi = "not reached" if math.isnan(row["high"]) else format_number(row["high"])
            hi_id = "belum tercapai" if math.isnan(row["high"]) else format_number(row["high"])
            lo = format_number(row["low"]) if not math.isnan(row["low"]) else "n/a"
            fit_en.append(
                f"{who}half of the {row['n']} cases had the event by {unit} = {format_number(row['median'])} "
                f"({level}% CI {lo} to {hi}); {row['events']} events in all."
            )
            fit_id.append(
                f"{who_id}separuh dari {row['n']} kasus mengalami kejadian pada {unit} = "
                f"{format_number(row['median'])} (CI {level}% {lo} sampai {hi_id}); total {row['events']} kejadian."
            )
    for a in ats:
        lab = "" if group is None else f" in group {a['group']}"
        lab_id = "" if group is None else f" pada kelompok {a['group']}"
        fit_en.append(
            f"Share still event-free at {unit} = {format_number(a['time'])}{lab}: "
            f"{100 * a['survival']:.1f}% ({level}% CI {100 * a['low']:.1f}% to {100 * a['high']:.1f}%)."
        )
        fit_id.append(
            f"Porsi yang belum mengalami kejadian pada {unit} = {format_number(a['time'])}{lab_id}: "
            f"{100 * a['survival']:.1f}% (CI {level}% {100 * a['low']:.1f}% sampai {100 * a['high']:.1f}%)."
        )
    results: list[Result] = []
    notes, notes_id = [], []
    if dropped:
        notes.append(f"{dropped} rows with a missing time, event or group were left out.")
        notes_id.append(f"{dropped} baris dengan waktu, kejadian atau kelompok yang kosong tidak dipakai.")
    if group is not None and frame.g.nunique() >= 2:
        results.append(logrank(frame.rename(columns={"t": time, "e": event, "g": group}), time, event, group))
    results.append(_censoring_check(frame.e.to_numpy(float), frame.t.to_numpy(float)))
    report = EstimateReport(
        title="Checks for the survival curves",
        results=results,
        notes=notes,
        notes_id=notes_id,
        model="Kaplan-Meier survival curves",
        model_id="Kurva survival Kaplan-Meier",
        about=(
            "Shows the share of cases still event-free over time. Cases that leave the study before the event "
            "(censored) count while they are watched and then drop out, so they are not wrongly treated as "
            "event-free forever."
        ),
        about_id=(
            "Menunjukkan porsi kasus yang belum mengalami kejadian dari waktu ke waktu. Kasus yang keluar dari "
            "penelitian sebelum kejadian (tersensor) dihitung selama diamati lalu dikeluarkan, sehingga tidak "
            "keliru dianggap bebas kejadian selamanya."
        ),
        reading=(
            "The median is the time by which half of the cases had the event. 'Not reached' means fewer than half "
            "had it by the end of follow-up."
        ),
        reading_id=(
            "Median adalah waktu ketika separuh kasus sudah mengalami kejadian. 'Belum tercapai' berarti kurang "
            "dari separuh yang mengalaminya sampai akhir pengamatan."
        ),
        fit=fit_en,
        fit_id=fit_id,
        coefficients=coefs,
        estimates={"medians": medians.to_dict(orient="records")},
        tables={"survival": life, "medians": medians, **({"at": pd.DataFrame(ats)} if ats else {})},
        plot_data={"kind": "km", "time": time},
    )
    return report


def _censoring_check(e: np.ndarray, t: np.ndarray) -> Result:
    n = e.size
    share = 1 - e.mean() if n else float("nan")
    events = int(e.sum())
    # Censoring that piles up early is a warning sign; report the share censored before the median time.
    heavy = share > 0.7
    few = events < 10
    problem: bool | None = bool(few or heavy)
    if few:
        verdict = (
            f"Only {events} events were seen among {n} cases, which is too few for steady estimates.",
            f"Hanya {events} kejadian yang teramati dari {n} kasus, terlalu sedikit untuk estimasi yang stabil.",
        )
        meaning = (
            "Survival analysis learns from events, not from cases. With under 10 events, curves jump in big steps "
            "and tests have little power.",
            "Analisis survival belajar dari kejadian, bukan dari jumlah kasus. Dengan kurang dari 10 kejadian, "
            "kurva melompat besar dan uji memiliki daya yang rendah.",
        )
        nxt = (
            "Report the numbers as a first look only, or follow the cases for longer to see more events.",
            "Laporkan angkanya sebagai gambaran awal saja, atau amati kasus lebih lama agar lebih banyak kejadian.",
        )
    elif heavy:
        verdict = (
            f"{100 * share:.0f}% of the cases were censored (event not seen), which is a lot.",
            f"{100 * share:.0f}% kasus tersensor (kejadian tidak teramati), dan itu banyak.",
        )
        meaning = (
            "The curves still work if cases leave the study for reasons unrelated to their risk. If the people "
            "who left were sicker or healthier than those who stayed, the curves will be off.",
            "Kurva tetap sahih jika kasus keluar dari penelitian karena alasan yang tidak terkait dengan risikonya. "
            "Jika yang keluar lebih sakit atau lebih sehat daripada yang bertahan, kurvanya akan meleset.",
        )
        nxt = (
            "Write down why cases were censored. Compare those who left early with those who stayed, for example "
            "by age.",
            "Catat mengapa kasus tersensor. Bandingkan yang keluar lebih awal dengan yang bertahan, misalnya "
            "menurut usia.",
        )
    else:
        verdict = (
            f"{events} events among {n} cases ({100 * share:.0f}% censored), enough for the curves.",
            f"{events} kejadian dari {n} kasus ({100 * share:.0f}% tersensor), cukup untuk kurvanya.",
        )
        meaning = (
            "There are enough events for the curves and tests to be steady. Censoring is assumed to be unrelated "
            "to each case's risk.",
            "Jumlah kejadian cukup agar kurva dan uji stabil. Penyensoran dianggap tidak terkait dengan risiko "
            "tiap kasus.",
        )
        nxt = ("No change needed for this issue.", "Tidak perlu perubahan untuk masalah ini.")
    return bi_result(
        test=("Events and censoring (data check)", "Kejadian dan penyensoran (pemeriksaan data)"),
        key="censoring",
        checks=(
            "Whether there are enough events, and how many cases left before the event was seen (censored).",
            "Apakah jumlah kejadian cukup, dan berapa banyak kasus yang keluar sebelum kejadian teramati "
            "(tersensor).",
        ),
        statistic=None,
        p_value=None,
        alpha=None,
        problem=problem,
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        outcome="few" if few else ("heavy" if heavy else "ok"),
        details={
            "events": events,
            "nobs": n,
            "censored_share": share,
            "max_time": float(np.max(t)) if n else None,
        },
    )


# ---------------------------------------------------------------------------------------------------
# Cox proportional hazards
# ---------------------------------------------------------------------------------------------------


def _term_slices(model) -> dict[str, slice]:
    data = getattr(model, "data", None)
    info = getattr(data, "design_info", None) or getattr(data, "model_spec", None)
    slices = getattr(info, "term_name_slices", None)
    names = list(model.exog_names)
    if slices:
        out = {str(k): v for k, v in slices.items() if k != "Intercept" and v.stop > v.start}
        if sum(v.stop - v.start for v in out.values()) == len(names):
            return out
    return {n: slice(i, i + 1) for i, n in enumerate(names)}


def _risk_sets(model):
    """Per stratum: times, status, covariates and linear predictor, sorted by time."""
    m = model
    t = np.asarray(m.endog, dtype=float)
    s = np.asarray(m.status, dtype=float)
    x = np.asarray(m.exog, dtype=float)
    return t, s, x


def _strata_index(model) -> list[np.ndarray]:
    surv = model.surv
    rows = getattr(surv, "stratum_rows", None)
    if rows is None:
        return [np.arange(len(model.endog))]
    return [np.asarray(r) for r in rows]


def _zph_pieces(model, params: np.ndarray, g_of_time: np.ndarray):
    """Score for adding x * g(t) to each coefficient and the full information matrix,
    with Breslow or Efron handling of tied event times (R: cox.zph's C routine)."""
    t, s, x = _risk_sets(model)
    p = x.shape[1]
    off = np.zeros_like(t) if model.offset is None else np.asarray(model.offset, float)
    eta = x @ params + off
    w = np.exp(eta - eta.max())
    efron = model.ties == "efron"
    u = np.zeros(p)
    info = np.zeros((2 * p, 2 * p))
    schoen_rows, schoen_time, schoen_g = [], [], []
    for rows in _strata_index(model):
        ts, ss, xs, ws, gs = t[rows], s[rows], x[rows], w[rows], g_of_time[rows]
        for tu in np.unique(ts[ss == 1]):
            risk = ts >= tu
            dead = (ts == tu) & (ss == 1)
            d = int(dead.sum())
            g = gs[dead][0]
            r0 = ws[risk].sum()
            r1 = ws[risk] @ xs[risk]
            r2 = (xs[risk] * ws[risk][:, None]).T @ xs[risk]
            d0 = ws[dead].sum()
            d1 = ws[dead] @ xs[dead]
            d2 = (xs[dead] * ws[dead][:, None]).T @ xs[dead]
            means = np.zeros(p)
            v = np.zeros((p, p))
            for k in range(d):
                f = k / d if efron else 0.0
                s0 = r0 - f * d0
                s1 = r1 - f * d1
                s2 = r2 - f * d2
                mk = s1 / s0
                means += mk
                v += s2 / s0 - np.outer(mk, mk)
            resid = xs[dead].sum(axis=0) - means
            u += g * resid
            info[:p, :p] += v
            info[:p, p:] += g * v
            info[p:, :p] += g * v
            info[p:, p:] += g * g * v
            # Schoenfeld residuals, one per event (tied events share the average).
            for i in np.where(dead)[0]:
                schoen_rows.append(xs[i] - means / d)
                schoen_time.append(tu)
                schoen_g.append(g)
    return u, info, np.array(schoen_rows), np.array(schoen_time), np.array(schoen_g)


def _km_transform(t: np.ndarray, s: np.ndarray) -> np.ndarray:
    """1 - KM(t-) for every row, R's 'km' transform for cox.zph."""
    tab = _km_table(t, s, 1.96, "log")
    times = tab.time.to_numpy()
    surv = np.r_[1.0, tab.survival.to_numpy()]
    idx = np.searchsorted(times, t, side="left")  # number of distinct times strictly below t
    return 1 - surv[idx]


def proportional_hazards(model, transform: str = "km", alpha: float = 0.05) -> Report:
    """Grambsch-Therneau check: does each hazard ratio stay the same over time?

    A Cox model assumes that a predictor multiplies the risk by the same amount
    at every point in time (proportional hazards). This test asks, for each
    term and for the model as a whole, whether its effect drifts with time.

    Parameters
    ----------
    model : fitted Cox model
        From :func:`cox`, or statsmodels ``smf.phreg(...).fit()``.
    transform : {"km", "rank", "identity", "log"}, default "km"
        The scale of time the effect may drift on, as in R's ``cox.zph``.
    alpha : float, default 0.05

    Returns
    -------
    Report
        One result per term plus a "GLOBAL" result for the whole model.
        ``details["residuals"]`` on each result holds the scaled Schoenfeld
        residuals for a plot (``pm.plot``-style: ``report.plot()`` from
        :func:`cox`).

    Notes
    -----
    This is the score test of survival 3.x (Therneau, 2019+), computed with
    the full information matrix, and matches ``survival::cox.zph`` in R,
    including Efron and Breslow ties and strata.
    """
    alpha = check_alpha(alpha)
    res = _as_phreg(model)
    m = res.model
    if m.entry is not None and np.any(np.asarray(m.entry) > 0):
        raise ValueError(
            "proportional_hazards() does not handle late entry (start-stop data) yet. Fit the model without "
            "entry times, or check the hazards with a plot of the Schoenfeld residuals."
        )
    if transform not in ("km", "rank", "identity", "log"):
        raise ValueError("transform must be 'km', 'rank', 'identity' or 'log'.")
    t = np.asarray(m.endog, float)
    s = np.asarray(m.status, float)
    if transform == "km":
        tt = _km_transform(t, s)
    elif transform == "rank":
        tt = stats.rankdata(t)
    elif transform == "log":
        tt = np.log(t)
    else:
        tt = t.copy()
    g = tt - tt[s == 1].mean()
    params = np.asarray(res.params, float)
    u, info, schoen, stime, sg = _zph_pieces(m, params, g)
    p = params.size
    terms = _term_slices(m)
    results = []
    tvals = sg + tt[s == 1].mean() if schoen.size else np.array([])
    cov = np.asarray(res.cov_params(), float)
    n_ev = schoen.shape[0]
    scaled = params + n_ev * schoen @ cov if schoen.size else np.empty((0, p))
    names = list(m.exog_names)
    for term, sl in list(terms.items()) + [("GLOBAL", slice(0, p))]:
        jj = list(range(sl.start, sl.stop))
        kk = list(range(p)) + [j + p for j in jj]
        uu = np.r_[np.zeros(p), u[jj]]
        stat = float(uu @ np.linalg.solve(info[np.ix_(kk, kk)], uu))
        df = len(jj)
        pv = float(stats.chi2.sf(stat, df))
        results.append(_ph_result(term, stat, df, pv, alpha, transform))
        if term != "GLOBAL":
            results[-1].details["residuals"] = {
                "time": stime.tolist(),
                "g": tvals.tolist(),
                **{names[j]: scaled[:, j].tolist() for j in jj},
            }
    rep = Report(title="Proportional hazards check (Grambsch-Therneau)", results=results)
    return rep


def _ph_result(term, stat, df, p, alpha, transform) -> Result:
    whole = term == "GLOBAL"
    what = ("the model as a whole", "model secara keseluruhan") if whole else (f"'{term}'", f"'{term}'")
    problem = p < alpha
    if problem:
        verdict = (
            f"The effect of {what[0]} changes over time ({p_phrase(p)}, below {alpha:g}).",
            f"Pengaruh {what[1]} berubah dari waktu ke waktu ({p_phrase(p)}, di bawah {alpha:g}).",
        )
        meaning = (
            "Its hazard ratio is an average over the follow-up: it may be stronger early on and weaker later, or "
            "the other way round. The p-values for this term can mislead.",
            "Hazard ratio-nya merupakan rata-rata selama pengamatan: bisa lebih kuat di awal dan lebih lemah di "
            "akhir, atau sebaliknya. p-value untuk istilah ini bisa menyesatkan.",
        )
        nxt = (
            "Plot the residuals with report.plot() to see how the effect moves. Then either stratify on it "
            "(strata= in pm.cox), split time into periods, or let the effect change with time.",
            "Gambar residualnya dengan report.plot() untuk melihat bagaimana pengaruhnya bergerak. Lalu "
            "stratifikasi variabel itu (strata= pada pm.cox), bagi waktu menjadi periode, atau biarkan pengaruhnya "
            "berubah menurut waktu.",
        )
        if whole:
            nxt = (
                "Look at the lines for each term to see which one drifts.",
                "Lihat baris tiap istilah untuk mengetahui mana yang bergeser.",
            )
    else:
        verdict = (
            f"No clear sign that the effect of {what[0]} changes over time ({p_phrase(p)}, not below {alpha:g}).",
            f"Tidak ada tanda jelas bahwa pengaruh {what[1]} berubah dari waktu ke waktu ({p_phrase(p)}, tidak di "
            f"bawah {alpha:g}).",
        )
        meaning = (
            "The proportional hazards assumption looks reasonable here, so one hazard ratio sums up the effect.",
            "Asumsi proportional hazards tampak wajar di sini, jadi satu hazard ratio cukup merangkum pengaruhnya.",
        )
        nxt = ("No change needed for this issue.", "Tidak perlu perubahan untuk masalah ini.")
    return bi_result(
        test=(
            f"Proportional hazards: {term} (Grambsch-Therneau)",
            f"Proportional hazards: {term} (Grambsch-Therneau)",
        ),
        key="proportional_hazards",
        checks=(
            "Whether the hazard ratio stays the same over the whole follow-up, as a Cox model assumes.",
            "Apakah hazard ratio tetap sama sepanjang pengamatan, seperti yang diasumsikan model Cox.",
        ),
        statistic=stat,
        p_value=p,
        alpha=alpha,
        problem=problem,
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        outcome="drift" if problem else "ok",
        statistic_name="chi-squared",
        details={"term": term, "df": df, "transform": transform},
    )


def _as_phreg(model):
    inner = getattr(model, "fitted", None)
    if inner is not None and type(getattr(inner, "model", None)).__name__ == "PHReg":
        return inner
    if type(getattr(model, "model", None)).__name__ != "PHReg":
        raise TypeError(
            "Expected a Cox model: the result of pm.cox(...) or smf.phreg('time ~ x', data=df, "
            "status=df['event']).fit()."
        )
    return model


def concordance(model) -> float:
    """Harrell's C: the share of comparable pairs the model puts in the right order.

    0.5 is no better than a coin; 1 is perfect. Ties in the risk score count
    half. Pairs are comparable when the shorter time is an event (R:
    ``survival::concordance``, ``timewt = "n"``).
    """
    res = _as_phreg(model)
    m = res.model
    t = np.asarray(m.endog, float)
    s = np.asarray(m.status, float)
    risk = np.asarray(m.exog, float) @ np.asarray(res.params, float)
    # Rows with the same covariates can get risk scores that differ in the last
    # bit, depending on the machine's maths library. Treat those as ties.
    tol = 1e-10 * max(1.0, float(np.max(np.abs(risk), initial=0.0)))
    conc = disc = tied = 0.0
    for rows in _strata_index(m):
        tt, ss, rr = t[rows], s[rows], risk[rows]
        for i in np.where(ss == 1)[0]:
            later = tt > tt[i]
            # A censored case at the same time also outlived the event (R counts it).
            later |= (tt == tt[i]) & (ss == 0)
            gap = rr[i] - rr[later]
            conc += np.sum(gap > tol)
            disc += np.sum(gap < -tol)
            tied += np.sum(np.abs(gap) <= tol)
    total = conc + disc + tied
    return float((conc + tied / 2) / total) if total else float("nan")


def explain_cox(model, alpha: float = 0.05, checks: bool = True) -> EstimateReport:
    """Read a fitted Cox model in plain English (used by :func:`plainmetrics.explain`)."""
    alpha = check_alpha(alpha)
    res = _as_phreg(model)
    m = res.model
    names = list(m.exog_names)
    b = np.asarray(res.params, float)
    se = np.asarray(res.bse, float)
    z = stats.norm.ppf(1 - alpha / 2)
    pv = 2 * stats.norm.sf(np.abs(b / se))
    level = ci_level(alpha)
    coefs = []
    for name, bi, si, pi in zip(names, b, se, pv, strict=True):
        hr, lo, hi = math.exp(bi), math.exp(bi - z * si), math.exp(bi + z * si)
        pct = (hr - 1) * 100
        evid = "clear" if pi < alpha else "not clear"
        evid_id = "jelas" if pi < alpha else "tidak jelas"
        is_cat = "[T." in name
        unit = "compared with the reference group" if is_cat else "for each one-unit increase"
        unit_id = "dibandingkan kelompok acuan" if is_cat else "untuk setiap kenaikan satu unit"
        direction = "higher" if hr >= 1 else "lower"
        direction_id = "lebih tinggi" if hr >= 1 else "lebih rendah"
        en = (
            f"{name}: hazard ratio {format_number(hr)} ({level}% CI {format_number(lo)} to {format_number(hi)}). "
            f"The risk of the event at any moment is {abs(pct):.0f}% {direction} {unit}, holding the others "
            f"fixed; the evidence is {evid} ({p_phrase(pi)})."
        )
        id_ = (
            f"{name}: hazard ratio {format_number(hr)} (CI {level}% {format_number(lo)} sampai "
            f"{format_number(hi)}). Risiko kejadian pada setiap saat {abs(pct):.0f}% {direction_id} {unit_id}, "
            f"dengan variabel lain tetap; buktinya {evid_id} ({p_phrase(pi)})."
        )
        coefs.append(coef(name, bi, bi - z * si, bi + z * si, pi, alpha, (en, id_), hr, "hazard ratio"))
    n = int(len(m.endog))
    events = int(np.sum(m.status))
    ll = float(res.llf)
    ll0 = float(m.loglike(np.zeros_like(b)))
    lr = 2 * (ll - ll0)
    lr_p = float(stats.chi2.sf(lr, b.size))
    c = concordance(res)
    fit = [
        f"{n} cases, {events} events; ties handled by the {m.ties.title()} method.",
        f"Likelihood ratio test that all hazard ratios are 1: chi-squared = {format_number(lr)} on {b.size} df, "
        f"{p_phrase(lr_p)}.",
        f"Concordance (Harrell's C) = {format_number(c)}: the model ranks {100 * c:.0f}% of comparable pairs in "
        "the right order (0.5 is a coin toss, 0.7 or more is good).",
    ]
    fit_id = [
        f"{n} kasus, {events} kejadian; waktu kembar ditangani dengan metode {m.ties.title()}.",
        f"Uji likelihood ratio bahwa semua hazard ratio = 1: chi-kuadrat = {format_number(lr)} dengan {b.size} "
        f"df, {p_phrase(lr_p)}.",
        f"Konkordansi (C Harrell) = {format_number(c)}: model mengurutkan {100 * c:.0f}% pasangan yang bisa "
        "dibandingkan dengan benar (0,5 sama dengan lempar koin, 0,7 atau lebih baik).",
    ]
    results: list[Result] = []
    notes: list[str] = []
    if checks:
        try:
            results += proportional_hazards(res, alpha=alpha).results
        except (ValueError, np.linalg.LinAlgError) as err:
            notes.append(f"The proportional hazards check was skipped: {err}")
        results.append(_epv_check(events, b.size))
    return EstimateReport(
        title=f"Checks for this model (n = {n})",
        results=results,
        notes=notes,
        model="Cox proportional hazards model (survival)",
        model_id="Model Cox proportional hazards (survival)",
        about=(
            "Models how fast the event happens (the hazard) without assuming a shape for the survival curve. Each "
            "predictor multiplies the hazard by a fixed amount, its hazard ratio."
        ),
        about_id=(
            "Memodelkan seberapa cepat kejadian terjadi (hazard) tanpa mengasumsikan bentuk kurva survival. Tiap "
            "prediktor mengalikan hazard dengan besaran tetap, yaitu hazard ratio-nya."
        ),
        reading=(
            "A hazard ratio above 1 means the event comes sooner, below 1 later. 1.25 means a 25% higher risk at "
            "any moment. These are associations unless the design supports a causal reading."
        ),
        reading_id=(
            "Hazard ratio di atas 1 berarti kejadian datang lebih cepat, di bawah 1 lebih lambat. 1,25 berarti "
            "risiko 25% lebih tinggi pada setiap saat. Ini asosiasi, kecuali desain penelitian mendukung "
            "tafsiran sebab-akibat."
        ),
        fit=fit,
        fit_id=fit_id,
        coefficients=coefs,
        estimates={"concordance": c, "lr_stat": lr, "lr_p": lr_p, "events": events, "nobs": n},
        tables={
            "hazard_ratios": pd.DataFrame(
                {
                    "term": names,
                    "coef": b,
                    "hazard_ratio": np.exp(b),
                    "se": se,
                    "low": np.exp(b - z * se),
                    "high": np.exp(b + z * se),
                    "p_value": pv,
                }
            )
        },
        fitted=res,
        plot_data={"kind": "zph"},
    )


def _epv_check(events: int, k: int) -> Result:
    epv = events / max(k, 1)
    problem = epv < 10
    if problem:
        verdict = (
            f"Only {format_number(epv, 1)} events per predictor ({events} events, {k} coefficients).",
            f"Hanya {format_number(epv, 1)} kejadian per prediktor ({events} kejadian, {k} koefisien).",
        )
        meaning = (
            "With fewer than about 10 events per coefficient, Cox estimates can be biased and their confidence "
            "intervals too narrow.",
            "Dengan kurang dari sekitar 10 kejadian per koefisien, estimasi Cox bisa bias dan selang "
            "kepercayaannya terlalu sempit.",
        )
        nxt = (
            "Use fewer predictors (keep those your question needs), merge rare categories, or report the model as "
            "exploratory.",
            "Gunakan lebih sedikit prediktor (pertahankan yang dibutuhkan pertanyaan Anda), gabungkan kategori "
            "yang jarang, atau laporkan model sebagai eksploratif.",
        )
    else:
        verdict = (
            f"{format_number(epv, 1)} events per predictor, enough for steady estimates.",
            f"{format_number(epv, 1)} kejadian per prediktor, cukup untuk estimasi yang stabil.",
        )
        meaning = (
            "There are enough events for the number of coefficients.",
            "Jumlah kejadian cukup untuk banyaknya koefisien.",
        )
        nxt = ("No change needed for this issue.", "Tidak perlu perubahan untuk masalah ini.")
    return bi_result(
        test=("Events per predictor (sample size)", "Kejadian per prediktor (ukuran sampel)"),
        key="events_per_variable",
        checks=(
            "Whether there are enough events for the number of coefficients. A common rule is at least 10 events "
            "per coefficient (Peduzzi et al., 1995).",
            "Apakah jumlah kejadian cukup untuk banyaknya koefisien. Aturan umum: paling sedikit 10 kejadian per "
            "koefisien (Peduzzi dkk., 1995).",
        ),
        statistic=epv,
        p_value=None,
        alpha=None,
        problem=problem,
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        outcome="few" if problem else "ok",
        statistic_name="events per predictor",
        details={"events": events, "k": k},
    )


def cox(
    formula: str,
    data,
    time: str,
    event: str,
    ties: str = "efron",
    strata: str | None = None,
    alpha: float = 0.05,
    checks: bool = True,
) -> EstimateReport:
    """Fit a Cox proportional hazards model and explain it, with its checks.

    Parameters
    ----------
    formula : str
        The right-hand side, for example ``"age + C(sex) + treatment"``. A
        full formula ``"time ~ age + sex"`` also works.
    data : DataFrame
    time, event : str
        Follow-up time and event flag (1 = event, 0 = censored).
    ties : {"efron", "breslow"}, default "efron"
        How tied event times are handled. Efron is R's default and the more
        accurate one.
    strata : str, optional
        A column to stratify on: each level gets its own baseline hazard, so
        that variable need not meet the proportional hazards assumption.
    alpha : float, default 0.05
    checks : bool, default True

    Returns
    -------
    EstimateReport
        Hazard ratios with confidence intervals, likelihood ratio test,
        concordance, the proportional hazards check and the events-per-predictor
        check. ``.fitted`` is the statsmodels ``PHRegResults``.

    Notes
    -----
    Coefficients and standard errors match R's ``coxph`` (same ties method),
    the proportional hazards test matches ``cox.zph``.
    """
    import statsmodels.formula.api as smf

    alpha = check_alpha(alpha)
    if ties not in ("efron", "breslow"):
        raise ValueError("ties must be 'efron' or 'breslow'.")
    t, e = _time_event(data, time, event, "cox")
    rhs = formula.split("~", 1)[1] if "~" in formula else formula
    df = data.copy()
    df["_pm_time"] = t
    df["_pm_event"] = e
    cols = ["_pm_time", "_pm_event"] + ([strata] if strata else [])
    if strata:
        need_columns(data, [strata], "cox")
    df = df.dropna(subset=cols)
    if df["_pm_event"].sum() == 0:
        raise ValueError("cox(): there are no events (every case is censored), so there is nothing to model.")
    kw: dict[str, Any] = {"status": df["_pm_event"].to_numpy(float), "ties": ties}
    if strata:
        kw["strata"] = df[strata].to_numpy()
    try:
        mod = smf.phreg(f"_pm_time ~ {rhs}", df, **kw)
    except Exception as err:  # noqa: BLE001 - give a friendlier message
        raise ValueError(f"cox(): could not read the formula {formula!r}: {err}") from err
    res = mod.fit()
    return explain_cox(res, alpha=alpha, checks=checks)


# ---------------------------------------------------------------------------------------------------
# Parametric survival regression (accelerated failure time)
# ---------------------------------------------------------------------------------------------------

_DISTS = ("weibull", "exponential", "lognormal", "loglogistic")


def _logdens(z, dist):
    if dist in ("weibull", "exponential"):
        return z - np.exp(z), -np.exp(z)  # log f, log S of the extreme value distribution
    if dist == "lognormal":
        return stats.norm.logpdf(z), stats.norm.logsf(z)
    return z - 2 * np.logaddexp(0, z), -np.logaddexp(0, z)  # logistic


def _aft_negll(theta, logt, x, ev, dist):
    k = x.shape[1]
    b = theta[:k]
    log_sigma = 0.0 if dist == "exponential" else theta[k]
    sigma = math.exp(log_sigma)
    z = (logt - x @ b) / sigma
    lf, ls = _logdens(z, dist)
    ll = np.where(ev == 1, lf - log_sigma - logt, ls)
    return -float(np.sum(ll))


def _dlog(z, dist):
    """Derivatives of log f and log S with respect to z."""
    if dist in ("weibull", "exponential"):
        return 1 - np.exp(z), -np.exp(z)
    if dist == "lognormal":
        return -z, -np.exp(stats.norm.logpdf(z) - stats.norm.logsf(z))
    f = 1 / (1 + np.exp(-z))
    return 1 - 2 * f, -f


def _aft_grad(theta, logt, x, ev, dist):
    k = x.shape[1]
    log_sigma = 0.0 if dist == "exponential" else theta[k]
    sigma = math.exp(log_sigma)
    z = (logt - x @ theta[:k]) / sigma
    df_, ds_ = _dlog(z, dist)
    dz = np.where(ev == 1, df_, ds_)
    gb = -(dz / sigma) @ x
    if dist == "exponential":
        return -gb
    gs = np.sum(-dz * z - ev)
    return -np.r_[gb, gs]


def _num_hess(grad, x, h=1e-6):
    """Hessian by central differences of the exact gradient."""
    n = x.size
    hess = np.zeros((n, n))
    for i in range(n):
        e = np.zeros(n)
        e[i] = h
        hess[:, i] = (grad(x + e) - grad(x - e)) / (2 * h)
    return (hess + hess.T) / 2


@dataclass
class SurvivalFit:
    """A fitted parametric survival model (accelerated failure time form).

    log(time) = b0 + b1 x1 + ... + scale * error, as in R's ``survreg``.

    Attributes
    ----------
    params : pandas Series
        Coefficients on the log-time scale, then ``log(scale)`` for every
        distribution except the exponential.
    bse, pvalues : pandas Series
    llf, aic, bic : float
    scale : float
    dist : str
    """

    params: pd.Series
    bse: pd.Series
    pvalues: pd.Series
    cov: pd.DataFrame
    llf: float
    nobs: int
    events: int
    dist: str
    scale: float
    exog_names: list[str]
    data_info: dict[str, Any] = field(default_factory=dict)

    @property
    def model(self):
        return self

    @property
    def aic(self) -> float:
        return -2 * self.llf + 2 * self.params.size

    @property
    def bic(self) -> float:
        return -2 * self.llf + math.log(self.nobs) * self.params.size

    def conf_int(self, alpha: float = 0.05) -> pd.DataFrame:
        z = stats.norm.ppf(1 - alpha / 2)
        return pd.DataFrame({0: self.params - z * self.bse, 1: self.params + z * self.bse})

    def cov_params(self) -> pd.DataFrame:
        return self.cov

    def _pm_explain(self, alpha: float = 0.05, checks: bool = True) -> EstimateReport:
        return explain_survreg(self, alpha=alpha, checks=checks)

    def __repr__(self) -> str:
        return f"SurvivalFit(dist={self.dist!r}, n={self.nobs}, events={self.events}, llf={self.llf:.3f})"


def _fit_aft(logt, x, ev, dist, names):
    k = x.shape[1]
    # Start from least squares on the events, as survreg roughly does.
    b0 = np.linalg.lstsq(x, logt, rcond=None)[0]
    start = b0 if dist == "exponential" else np.r_[b0, 0.0]

    def fun(th):
        return _aft_negll(th, logt, x, ev, dist)

    def jac(th):
        return _aft_grad(th, logt, x, ev, dist)

    opt = optimize.minimize(fun, start, jac=jac, method="BFGS", options={"gtol": 1e-10, "maxiter": 10000})
    opt = optimize.minimize(
        fun,
        opt.x,
        jac=jac,
        method="Newton-CG",
        hess=lambda th: _num_hess(jac, th),
        options={"xtol": 1e-12, "maxiter": 200},
    )
    theta = opt.x
    hess = _num_hess(jac, theta)
    cov = np.linalg.inv(hess)
    pnames = list(names) + ([] if dist == "exponential" else ["log(scale)"])
    params = pd.Series(theta, index=pnames)
    bse = pd.Series(np.sqrt(np.diag(cov)), index=pnames)
    pv = pd.Series(2 * stats.norm.sf(np.abs(theta / bse.to_numpy())), index=pnames)
    scale = 1.0 if dist == "exponential" else math.exp(theta[k])
    return params, bse, pv, pd.DataFrame(cov, index=pnames, columns=pnames), -opt.fun, scale


def survival_regression(
    formula: str,
    data,
    time: str,
    event: str,
    dist: str = "weibull",
    alpha: float = 0.05,
    checks: bool = True,
) -> EstimateReport:
    """Fit a parametric survival model (Weibull, exponential, log-normal or log-logistic) and explain it.

    Parameters
    ----------
    formula : str
        Right-hand side, for example ``"age + C(sex)"`` (``"1"`` for no
        predictors). A full formula ``"time ~ age"`` also works.
    data : DataFrame
    time, event : str
        Follow-up time (above 0) and event flag (1 = event, 0 = censored).
    dist : {"weibull", "exponential", "lognormal", "loglogistic"}, default "weibull"
    alpha : float, default 0.05
    checks : bool, default True
        Compares the four distributions by AIC and, for Weibull, tests whether
        the simpler exponential model would do.

    Returns
    -------
    EstimateReport
        Time ratios (how much each predictor stretches or shrinks the time to
        the event) and, for Weibull and exponential, hazard ratios too.
        ``.fitted`` is a :class:`SurvivalFit`, which :func:`plainmetrics.explain`
        also reads.

    Notes
    -----
    Same model, parameters and log-likelihood as R's
    ``survreg(Surv(time, event) ~ ..., dist = ...)``.
    """
    alpha = check_alpha(alpha)
    fitted = fit_survival_regression(formula, data, time, event, dist)
    return explain_survreg(fitted, alpha=alpha, checks=checks)


def fit_survival_regression(formula: str, data, time: str, event: str, dist: str = "weibull") -> SurvivalFit:
    """Fit a parametric survival model and return the fitted :class:`SurvivalFit` (no explanation)."""
    from patsy import dmatrix

    if dist not in _DISTS:
        raise ValueError(f"dist must be one of {_DISTS}; got {dist!r}.")
    t, e = _time_event(data, time, event, "survival_regression", positive=True)
    rhs = formula.split("~", 1)[1] if "~" in formula else formula
    df = data.assign(_pm_time=t, _pm_event=e).dropna(subset=["_pm_time", "_pm_event"])
    try:
        x = dmatrix(rhs, df, return_type="dataframe", NA_action="drop")
    except Exception as err:  # noqa: BLE001
        raise ValueError(f"survival_regression(): could not read the formula {formula!r}: {err}") from err
    df = df.loc[x.index]
    logt = np.log(df["_pm_time"].to_numpy(float))
    ev = df["_pm_event"].to_numpy(float)
    if ev.sum() == 0:
        raise ValueError(
            "survival_regression(): there are no events (every case is censored), so nothing to fit."
        )
    params, bse, pv, cov, llf, scale = _fit_aft(logt, x.to_numpy(float), ev, dist, list(x.columns))
    return SurvivalFit(
        params=params,
        bse=bse,
        pvalues=pv,
        cov=cov,
        llf=llf,
        nobs=int(len(df)),
        events=int(ev.sum()),
        dist=dist,
        scale=scale,
        exog_names=list(x.columns),
        data_info={"formula": rhs.strip(), "time": time, "event": event, "x": x, "logt": logt, "ev": ev},
    )


_DIST_TEXT = {
    "weibull": ("Weibull", "the risk can rise or fall steadily over time"),
    "exponential": ("exponential", "the risk stays the same over time"),
    "lognormal": ("log-normal", "the risk rises and then falls"),
    "loglogistic": ("log-logistic", "the risk can rise and then fall"),
}
_DIST_TEXT_ID = {
    "weibull": "risiko bisa naik atau turun secara bertahap",
    "exponential": "risiko tetap sama sepanjang waktu",
    "lognormal": "risiko naik lalu turun",
    "loglogistic": "risiko bisa naik lalu turun",
}


def explain_survreg(fit: SurvivalFit, alpha: float = 0.05, checks: bool = True) -> EstimateReport:
    """Read a fitted :class:`SurvivalFit` in plain English."""
    alpha = check_alpha(alpha)
    z = stats.norm.ppf(1 - alpha / 2)
    level = ci_level(alpha)
    coefs = []
    for name in fit.exog_names:
        if name == "Intercept":
            continue
        b, s, p = fit.params[name], fit.bse[name], fit.pvalues[name]
        tr, lo, hi = math.exp(b), math.exp(b - z * s), math.exp(b + z * s)
        pct = abs(tr - 1) * 100
        longer = tr >= 1
        unit = "compared with the reference group" if "[T." in name else "for each one-unit increase"
        unit_id = "dibandingkan kelompok acuan" if "[T." in name else "untuk setiap kenaikan satu unit"
        evid = "clear" if p < alpha else "not clear"
        evid_id = "jelas" if p < alpha else "tidak jelas"
        en = (
            f"{name}: time ratio {format_number(tr)} ({level}% CI {format_number(lo)} to {format_number(hi)}). "
            f"The time until the event is {pct:.0f}% {'longer' if longer else 'shorter'} {unit}; the evidence is "
            f"{evid} ({p_phrase(p)})."
        )
        id_ = (
            f"{name}: rasio waktu {format_number(tr)} (CI {level}% {format_number(lo)} sampai {format_number(hi)}). "
            f"Waktu sampai kejadian {pct:.0f}% {'lebih panjang' if longer else 'lebih pendek'} {unit_id}; "
            f"buktinya {evid_id} ({p_phrase(p)})."
        )
        extra = {}
        if fit.dist in ("weibull", "exponential"):
            hr = math.exp(-b / fit.scale)
            extra["hazard_ratio"] = hr
            en += f" On the hazard scale this is a hazard ratio of {format_number(hr)}."
            id_ += f" Pada skala hazard, ini setara hazard ratio {format_number(hr)}."
        coefs.append(coef(name, b, b - z * s, b + z * s, p, alpha, (en, id_), tr, "time ratio", **extra))
    label, shape = _DIST_TEXT[fit.dist]
    fit_lines = [
        f"{fit.nobs} cases, {fit.events} events. Log-likelihood = {format_number(fit.llf)}, AIC = "
        f"{format_number(fit.aic)}.",
    ]
    fit_id = [
        f"{fit.nobs} kasus, {fit.events} kejadian. Log-likelihood = {format_number(fit.llf)}, AIC = "
        f"{format_number(fit.aic)}.",
    ]
    if fit.dist != "exponential":
        fit_lines.append(f"Scale = {format_number(fit.scale)}.")
        fit_id.append(f"Skala (scale) = {format_number(fit.scale)}.")
        if fit.dist == "weibull":
            shape_k = 1 / fit.scale
            trend = "rises" if shape_k > 1 else "falls"
            trend_id = "naik" if shape_k > 1 else "turun"
            fit_lines.append(
                f"Weibull shape = {format_number(shape_k)}: the risk {trend} as time goes on (1 would mean a "
                "steady risk)."
            )
            fit_id.append(
                f"Bentuk (shape) Weibull = {format_number(shape_k)}: risiko {trend_id} seiring waktu (1 berarti "
                "risiko tetap)."
            )
    results: list[Result] = []
    if checks:
        results += _distribution_checks(fit, alpha)
    return EstimateReport(
        title=f"Checks for this model (n = {fit.nobs})",
        results=results,
        model=f"Parametric survival model ({label}, accelerated failure time)",
        model_id=f"Model survival parametrik ({label}, accelerated failure time)",
        about=(
            f"Models the time until the event directly, assuming a {label} shape, where {shape}. Each predictor "
            "stretches or shrinks the time to the event."
        ),
        about_id=(
            f"Memodelkan waktu sampai kejadian secara langsung, dengan asumsi bentuk {label}, yaitu "
            f"{_DIST_TEXT_ID[fit.dist]}. Tiap prediktor memperpanjang atau memperpendek waktu sampai kejadian."
        ),
        reading=(
            "A time ratio of 1.20 means the event comes 20% later; 0.80 means 20% sooner. These are associations "
            "unless the design supports a causal reading."
        ),
        reading_id=(
            "Rasio waktu 1,20 berarti kejadian datang 20% lebih lambat; 0,80 berarti 20% lebih cepat. Ini "
            "asosiasi, kecuali desain mendukung tafsiran sebab-akibat."
        ),
        fit=fit_lines,
        fit_id=fit_id,
        coefficients=coefs,
        estimates={"llf": fit.llf, "aic": fit.aic, "scale": fit.scale, "dist": fit.dist},
        tables={
            "coefficients": pd.DataFrame(
                {"coef": fit.params, "se": fit.bse, "p_value": fit.pvalues, "time_ratio": np.exp(fit.params)}
            )
        },
        fitted=fit,
    )


def _distribution_checks(fit: SurvivalFit, alpha: float) -> list[Result]:
    info = fit.data_info
    x, logt, ev = info["x"].to_numpy(float), info["logt"], info["ev"]
    aics = {fit.dist: fit.aic}
    fits = {fit.dist: fit.llf}
    for d in _DISTS:
        if d not in aics:
            *_, llf, _scale = _fit_aft(logt, x, ev, d, list(info["x"].columns))
            k = x.shape[1] + (0 if d == "exponential" else 1)
            aics[d] = -2 * llf + 2 * k
            fits[d] = llf
    best = min(aics, key=aics.__getitem__)
    gap = aics[fit.dist] - aics[best]
    problem = gap > 2
    table = [{"dist": d, "aic": aics[d], "llf": fits[d]} for d in sorted(aics, key=aics.__getitem__)]
    if problem:
        verdict = (
            f"The {_DIST_TEXT[best][0]} shape fits better than {_DIST_TEXT[fit.dist][0]} (AIC lower by "
            f"{format_number(gap, 1)}).",
            f"Bentuk {_DIST_TEXT[best][0]} lebih cocok daripada {_DIST_TEXT[fit.dist][0]} (AIC lebih kecil "
            f"{format_number(gap, 1)}).",
        )
        meaning = (
            "The shape you chose for the risk over time fits these data less well, which can bias the time ratios "
            "and predictions.",
            "Bentuk risiko dari waktu ke waktu yang Anda pilih kurang cocok dengan data, sehingga rasio waktu dan "
            "prediksinya bisa bias.",
        )
        nxt = (
            f"Refit with dist='{best}' and compare the time ratios. If they barely move, either is fine to report.",
            f"Estimasi ulang dengan dist='{best}' dan bandingkan rasio waktunya. Jika hampir sama, keduanya boleh "
            "dilaporkan.",
        )
    else:
        verdict = (
            f"The {_DIST_TEXT[fit.dist][0]} shape fits about as well as any of the four (AIC within 2 of the best).",
            f"Bentuk {_DIST_TEXT[fit.dist][0]} cocok kira-kira sebaik yang terbaik dari empat bentuk (AIC "
            "berselisih kurang dari 2).",
        )
        meaning = (
            "No other shape for the risk over time clearly fits better.",
            "Tidak ada bentuk risiko lain yang jelas lebih cocok.",
        )
        nxt = ("No change needed for this issue.", "Tidak perlu perubahan untuk masalah ini.")
    out = [
        bi_result(
            test=("Choice of distribution (AIC)", "Pilihan distribusi (AIC)"),
            key="survival_distribution",
            checks=(
                "Which shape for the risk over time fits best: Weibull, exponential, log-normal or log-logistic. "
                "Lower AIC is better; a gap under 2 is a tie (Burnham & Anderson, 2002).",
                "Bentuk risiko mana yang paling cocok: Weibull, eksponensial, log-normal atau log-logistik. AIC "
                "lebih kecil lebih baik; selisih di bawah 2 dianggap seri (Burnham & Anderson, 2002).",
            ),
            statistic=gap,
            p_value=None,
            alpha=None,
            problem=problem,
            verdict=verdict,
            meaning=meaning,
            next_step=nxt,
            outcome="other_better" if problem else "ok",
            statistic_name="AIC gap",
            details={"table": table, "best": best},
        )
    ]
    if fit.dist == "weibull":
        lr = 2 * (fits["weibull"] - fits["exponential"])
        lr = max(lr, 0.0)
        p = float(stats.chi2.sf(lr, 1))
        flat = p >= alpha
        out.append(
            bi_result(
                test=(
                    "Is the risk steady? (Weibull vs exponential)",
                    "Apakah risikonya tetap? (Weibull vs eksponensial)",
                ),
                key="weibull_shape",
                checks=(
                    "Whether the risk changes over time, by testing the Weibull shape against a steady risk "
                    "(exponential).",
                    "Apakah risiko berubah seiring waktu, dengan menguji bentuk Weibull terhadap risiko yang tetap "
                    "(eksponensial).",
                ),
                statistic=lr,
                p_value=p,
                alpha=alpha,
                problem=False,
                verdict=(
                    (
                        f"The risk looks steady over time ({p_phrase(p)}, not below {alpha:g}).",
                        f"Risiko tampak tetap sepanjang waktu ({p_phrase(p)}, tidak di bawah {alpha:g}).",
                    )
                    if flat
                    else (
                        f"The risk changes over time ({p_phrase(p)}, below {alpha:g}), so Weibull is the right "
                        "choice over exponential.",
                        f"Risiko berubah seiring waktu ({p_phrase(p)}, di bawah {alpha:g}), jadi Weibull lebih tepat "
                        "daripada eksponensial.",
                    )
                ),
                meaning=(
                    (
                        "The simpler exponential model, with one fewer number, would describe these data as well.",
                        "Model eksponensial yang lebih sederhana, dengan satu parameter lebih sedikit, akan "
                        "menggambarkan data ini sama baiknya.",
                    )
                    if flat
                    else (
                        "An exponential model would wrongly assume the risk stays flat.",
                        "Model eksponensial akan keliru mengasumsikan risikonya datar.",
                    )
                ),
                next_step=(
                    (
                        "You may report the exponential model (dist='exponential') for simplicity; keeping Weibull "
                        "is also fine.",
                        "Anda boleh melaporkan model eksponensial (dist='exponential') agar sederhana; tetap "
                        "memakai Weibull juga boleh.",
                    )
                    if flat
                    else ("No change needed for this issue.", "Tidak perlu perubahan untuk masalah ini.")
                ),
                outcome="flat" if flat else "changes",
                statistic_name="chi-squared",
                details={"df": 1},
            )
        )
    return out
