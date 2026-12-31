"""Difference-in-differences and event studies that explain themselves.

- :func:`did`: the effect of a treatment from the change in treated units
  compared with the change in untreated units, with clustered standard
  errors, the 2x2 table of means, a parallel-trends check and a check for
  treatment that starts at different times.
- :func:`event_study`: effects period by period around the start of
  treatment, with a joint test that the periods before treatment show no
  effect (parallel pre-trends).

Standard errors are clustered (by unit, unless you choose otherwise) with the
small-sample correction of R's ``fixest`` and Stata's ``xtreg, fe
vce(cluster)``; inference uses t with G - 1 degrees of freedom.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ._compat import check_alpha
from ._estimate import EstimateReport, as_binary, bi_result, ci_level, coef, need_columns, need_frame
from ._ols import OLSFit, fit_ols
from ._result import Result, format_number, p_phrase


def _clean(data, cols, func):
    need_frame(data, func)
    need_columns(data, cols, func)
    sub = data[[c for c in dict.fromkeys(cols) if c is not None]].dropna()
    return sub, len(data) - len(sub)


def _covariates(sub: pd.DataFrame, covariates, func) -> pd.DataFrame:
    if not covariates:
        return pd.DataFrame(index=sub.index)
    x = pd.get_dummies(sub[list(covariates)], drop_first=True, dtype=float)
    bad = [c for c in x.columns if not np.issubdtype(x[c].dtype, np.number)]
    if bad:
        raise ValueError(f"{func}(): covariates {bad} are not numbers.")
    return x.astype(float)


def _few_clusters(g: int | None) -> Result:
    few = g is not None and g < 30
    if g is None:
        verdict = (
            "Standard errors are robust but not clustered, because no unit or cluster column was given.",
            "Standard error robust tetapi tidak dikelompokkan (cluster), karena tidak ada kolom unit atau klaster.",
        )
        meaning = (
            "If the same units are seen more than once, their errors are linked and these standard errors are "
            "too small.",
            "Jika unit yang sama diamati lebih dari sekali, galatnya saling terkait dan standard error ini terlalu "
            "kecil.",
        )
        nxt = (
            "Pass unit= (or cluster=) so standard errors are clustered by unit.",
            "Isi unit= (atau cluster=) agar standard error dikelompokkan per unit.",
        )
        problem: bool | None = None
    elif few:
        verdict = (
            f"Only {g} clusters, fewer than the 30 or so that clustered standard errors need.",
            f"Hanya {g} klaster, kurang dari sekitar 30 yang dibutuhkan standard error klaster.",
        )
        meaning = (
            "With few clusters, clustered standard errors are too small and p-values look stronger than they are "
            "(Cameron & Miller, 2015).",
            "Dengan sedikit klaster, standard error klaster terlalu kecil dan p-value tampak lebih kuat daripada "
            "seharusnya (Cameron & Miller, 2015).",
        )
        nxt = (
            "Use a wild cluster bootstrap for the p-value, or report the result with this warning.",
            "Gunakan wild cluster bootstrap untuk p-value, atau laporkan hasilnya dengan peringatan ini.",
        )
        problem = True
    else:
        verdict = (
            f"{g} clusters, enough for clustered standard errors.",
            f"{g} klaster, cukup untuk standard error klaster.",
        )
        meaning = (
            "Standard errors allow for errors that are linked within each cluster.",
            "Standard error memperhitungkan galat yang saling terkait di dalam tiap klaster.",
        )
        nxt = ("No change needed for this issue.", "Tidak perlu perubahan untuk masalah ini.")
        problem = False
    return bi_result(
        test=("Number of clusters (standard errors)", "Jumlah klaster (standard error)"),
        key="clusters",
        checks=(
            "Whether there are enough clusters (groups, such as units) for clustered standard errors to be "
            "trusted.",
            "Apakah jumlah klaster (kelompok, misalnya unit) cukup agar standard error klaster bisa dipercaya.",
        ),
        statistic=None if g is None else float(g),
        p_value=None,
        alpha=None,
        problem=problem,
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        outcome="none" if g is None else ("few" if few else "ok"),
        statistic_name="clusters",
        details={"clusters": g},
    )


def _pretrend_result(f: float, p: float, q: int, alpha: float, what: tuple[str, str], key="parallel_trends"):
    problem = p < alpha
    if problem:
        verdict = (
            f"Treated and untreated units were already moving apart before the treatment ({p_phrase(p)}, below "
            f"{alpha:g}).",
            f"Unit yang diberi perlakuan dan yang tidak sudah bergerak menjauh sebelum perlakuan ({p_phrase(p)}, "
            f"di bawah {alpha:g}).",
        )
        meaning = (
            "Difference-in-differences assumes the two groups would have moved in parallel without the treatment. "
            "Here they did not even before it, so part of the estimated effect may be a trend that was already "
            "there.",
            "Difference-in-differences mengasumsikan kedua kelompok akan bergerak sejajar tanpa perlakuan. Di "
            "sini keduanya tidak sejajar bahkan sebelum perlakuan, sehingga sebagian efek yang diestimasi mungkin "
            "hanya tren yang sudah ada.",
        )
        nxt = (
            "Plot the event study (pm.event_study(...).plot()) to see the gap. Consider adding covariates, a "
            "better-matched control group, or unit-specific trends, and report this check.",
            "Gambar event study (pm.event_study(...).plot()) untuk melihat selisihnya. Pertimbangkan menambah "
            "kovariat, kelompok kontrol yang lebih sepadan, atau tren khusus tiap unit, dan laporkan pemeriksaan "
            "ini.",
        )
    else:
        verdict = (
            f"No clear sign that the groups were moving apart before the treatment ({p_phrase(p)}, not below "
            f"{alpha:g}).",
            f"Tidak ada tanda jelas bahwa kelompok-kelompok sudah bergerak menjauh sebelum perlakuan ({p_phrase(p)}, "
            f"tidak di bawah {alpha:g}).",
        )
        meaning = (
            "The pre-treatment periods fit the parallel trends assumption. That supports the design, though it "
            "cannot prove the trends would have stayed parallel afterwards.",
            "Periode sebelum perlakuan sesuai dengan asumsi tren sejajar. Itu mendukung desainnya, meski tidak "
            "bisa membuktikan bahwa tren akan tetap sejajar sesudahnya.",
        )
        nxt = (
            "Report this check with the effect. A plot of the event study makes it easy to see.",
            "Laporkan pemeriksaan ini bersama efeknya. Grafik event study membuatnya mudah dilihat.",
        )
    return bi_result(
        test=(
            "Parallel trends before treatment (" + what[0] + ")",
            "Tren sejajar sebelum perlakuan (" + what[1] + ")",
        ),
        key=key,
        checks=(
            "Whether treated and untreated units moved in parallel before the treatment started, as "
            "difference-in-differences assumes.",
            "Apakah unit yang diberi perlakuan dan yang tidak bergerak sejajar sebelum perlakuan dimulai, seperti "
            "yang diasumsikan difference-in-differences.",
        ),
        statistic=f,
        p_value=p,
        alpha=alpha,
        problem=problem,
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        outcome="apart" if problem else "parallel",
        statistic_name="F",
        details={"df": q},
    )


def _staggered_result(starts: list[float]) -> Result:
    many = len(starts) > 1
    if many:
        verdict = (
            f"Treatment starts at {len(starts)} different times across units.",
            f"Perlakuan dimulai pada {len(starts)} waktu berbeda antarunit.",
        )
        meaning = (
            "With staggered starts and effects that grow or differ by start date, the usual two-way fixed effects "
            "estimate mixes good comparisons with bad ones (already-treated units used as controls) and can even "
            "get the sign wrong (Goodman-Bacon, 2021).",
            "Dengan waktu mulai yang berbeda dan efek yang tumbuh atau berbeda menurut waktu mulai, estimasi two-way "
            "fixed effects yang biasa mencampur perbandingan yang baik dengan yang buruk (unit yang sudah diberi "
            "perlakuan dipakai sebagai kontrol) dan bahkan bisa salah tanda (Goodman-Bacon, 2021).",
        )
        nxt = (
            "Check pm.event_study(...) with never-treated units as controls. For a robust estimate use the "
            "Callaway and Sant'Anna (2021) method (R package 'did'), and report both.",
            "Periksa pm.event_study(...) dengan unit yang tidak pernah diberi perlakuan sebagai kontrol. Untuk "
            "estimasi yang tahan masalah ini, gunakan metode Callaway dan Sant'Anna (2021) (paket R 'did'), dan "
            "laporkan keduanya.",
        )
    else:
        verdict = (
            "All treated units start treatment at the same time.",
            "Semua unit yang diberi perlakuan mulai pada waktu yang sama.",
        )
        meaning = (
            "The classic difference-in-differences comparison applies; staggered timing is not a concern.",
            "Perbandingan difference-in-differences klasik berlaku; waktu mulai yang berbeda tidak menjadi masalah.",
        )
        nxt = ("No change needed for this issue.", "Tidak perlu perubahan untuk masalah ini.")
    return bi_result(
        test=("Timing of treatment (staggered adoption)", "Waktu perlakuan (adopsi bertahap)"),
        key="staggered",
        checks=(
            "Whether all treated units start treatment at the same time. Staggered starts need a different "
            "estimator.",
            "Apakah semua unit yang diberi perlakuan mulai pada waktu yang sama. Waktu mulai yang berbeda "
            "memerlukan estimator lain.",
        ),
        statistic=float(len(starts)),
        p_value=None,
        alpha=None,
        problem=many,
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        outcome="staggered" if many else "single",
        statistic_name="start times",
        details={"starts": starts},
    )


def did(
    data,
    outcome: str,
    treated: str,
    post: str,
    unit: str | None = None,
    time: str | None = None,
    covariates: list[str] | None = None,
    cluster: str | None = None,
    alpha: float = 0.05,
) -> EstimateReport:
    """Difference-in-differences: the effect of a treatment, with its checks.

    Parameters
    ----------
    data : DataFrame
        One row per unit and period (panel) or per person (repeated cross
        sections).
    outcome : str
        The outcome column.
    treated : str
        1 for units that get the treatment (at any point), 0 for the others.
    post : str
        1 for periods after the treatment starts, 0 before.
    unit, time : str, optional
        Unit and period columns. With both, the model uses unit and period
        fixed effects (two-way fixed effects); standard errors are clustered
        by unit, and the parallel-trends and timing checks are run.
    covariates : list of str, optional
        Control variables. Text columns become dummies.
    cluster : str, optional
        Cluster the standard errors on this column instead of ``unit``.
    alpha : float, default 0.05

    Returns
    -------
    EstimateReport
        ``.estimates["att"]`` is the effect on the treated, with ``se``,
        ``p_value``, ``low`` and ``high``. ``.tables["means"]`` is the 2x2
        table of average outcomes.

    Notes
    -----
    The estimate is the coefficient of ``treated:post`` in the model of R's
    ``feols(y ~ treated:post | unit + time, cluster = ~unit)``; estimates and
    clustered standard errors are checked against R (``lm`` with dummies and
    ``sandwich::vcovCL`` with fixest's small-sample correction).
    """
    alpha = check_alpha(alpha)
    covariates = list(covariates or [])
    cols = [outcome, treated, post, unit, time, cluster, *covariates]
    sub, dropped = _clean(data, cols, "did")
    if sub.empty:
        raise ValueError("did(): no rows are left after dropping missing values.")
    y = pd.to_numeric(sub[outcome], errors="coerce")
    if y.isna().any():
        raise ValueError(f"did(): '{outcome}' must be numbers.")
    tr = as_binary(sub[treated], treated, "did")
    po = as_binary(sub[post], post, "did")
    if tr.nunique() < 2 or po.nunique() < 2:
        raise ValueError(
            "did(): both groups (treated 0 and 1) and both periods (post 0 and 1) are needed. Check the "
            f"'{treated}' and '{post}' columns."
        )
    d = (tr * po).rename("treated:post")
    xcov = _covariates(sub, covariates, "did")
    fe = []
    nested = 0
    clus = sub[cluster].to_numpy() if cluster else (sub[unit].to_numpy() if unit else None)
    if unit and time:
        x = pd.concat([pd.Series(1.0, index=sub.index, name="const"), d, xcov], axis=1)
        fe = [sub[unit].to_numpy(), sub[time].to_numpy()]
        if clus is not None and _nested(sub[unit].to_numpy(), clus):
            nested = sub[unit].nunique() - 1
        design = "two-way fixed effects (unit and period)"
        design_id = "two-way fixed effects (unit dan periode)"
    else:
        x = pd.concat(
            [pd.Series(1.0, index=sub.index, name="const"), tr.rename(treated), po.rename(post), d, xcov],
            axis=1,
        )
        design = "2x2 regression (treated, post and their product)"
        design_id = "regresi 2x2 (treated, post dan hasil kalinya)"
    fit = fit_ols(y.to_numpy(float), x, fe=fe, cluster=clus, nested_k=nested)
    est = fit.row("treated:post", alpha)
    means = (
        pd.DataFrame(
            {
                "y": y,
                "group": tr.map({1.0: "treated", 0.0: "control"}),
                "period": po.map({1.0: "after", 0.0: "before"}),
            }
        )
        .groupby(["group", "period"])["y"]
        .mean()
        .unstack()
        .reindex(index=["treated", "control"], columns=["before", "after"])
    )
    simple = (means.loc["treated", "after"] - means.loc["treated", "before"]) - (
        means.loc["control", "after"] - means.loc["control", "before"]
    )
    base = means.loc["treated", "before"]
    level = ci_level(alpha)
    att = est["estimate"]
    pct = (100 * att / base) if base and np.isfinite(base) and base != 0 else None
    evid = "clear" if est["p_value"] < alpha else "not clear"
    evid_id = "jelas" if est["p_value"] < alpha else "tidak jelas"
    way = "raised" if att >= 0 else "lowered"
    way_id = "menaikkan" if att >= 0 else "menurunkan"
    pct_en = f", about {abs(pct):.0f}% of the treated group's level before" if pct is not None else ""
    pct_id = (
        f", sekitar {abs(pct):.0f}% dari tingkat kelompok perlakuan sebelumnya" if pct is not None else ""
    )
    sentence = (
        f"Effect of the treatment on the treated: {format_number(att)} ({level}% CI {format_number(est['low'])} "
        f"to {format_number(est['high'])}). The treatment {way} {outcome} by {format_number(abs(att))}{pct_en}; "
        f"the evidence is {evid} ({p_phrase(est['p_value'])}).",
        f"Efek perlakuan pada yang diberi perlakuan: {format_number(att)} (CI {level}% "
        f"{format_number(est['low'])} sampai {format_number(est['high'])}). Perlakuan {way_id} {outcome} sebesar "
        f"{format_number(abs(att))}{pct_id}; buktinya {evid_id} ({p_phrase(est['p_value'])}).",
    )
    coefs = [
        coef(
            "treated:post",
            att,
            est["low"],
            est["high"],
            est["p_value"],
            alpha,
            sentence,
            att,
            "effect on the treated",
            se=est["se"],
            percent_of_baseline=pct,
        )
    ]
    fit_en = [
        f"Design: {design}. {fit.nobs} rows"
        + (f", {fit.n_clusters} clusters" if fit.n_clusters else "")
        + f", R-squared {format_number(fit.r2)}.",
    ]
    if np.isfinite(simple):
        fit_en.append(
            "Average outcome, treated group: "
            f"{format_number(means.loc['treated', 'before'])} before, {format_number(means.loc['treated', 'after'])} "
            f"after. Control group: {format_number(means.loc['control', 'before'])} before, "
            f"{format_number(means.loc['control', 'after'])} after. Raw difference-in-differences: "
            f"{format_number(simple)}."
        )
    fit_id = [
        f"Desain: {design_id}. {fit.nobs} baris"
        + (f", {fit.n_clusters} klaster" if fit.n_clusters else "")
        + f", R-kuadrat {format_number(fit.r2)}.",
    ]
    if np.isfinite(simple):
        fit_id.append(
            "Rata-rata hasil, kelompok perlakuan: "
            f"{format_number(means.loc['treated', 'before'])} sebelum, {format_number(means.loc['treated', 'after'])} "
            f"sesudah. Kelompok kontrol: {format_number(means.loc['control', 'before'])} sebelum, "
            f"{format_number(means.loc['control', 'after'])} sesudah. Difference-in-differences mentah: "
            f"{format_number(simple)}."
        )
    results: list[Result] = []
    notes, notes_id = [], []
    if dropped:
        notes.append(f"{dropped} rows with missing values were left out.")
        notes_id.append(f"{dropped} baris dengan nilai kosong tidak dipakai.")
    if unit and time:
        pre = _linear_pretrend(sub, y, tr, po, unit, time, clus, alpha)
        if pre is not None:
            results.append(pre)
        else:
            notes.append(
                "The parallel-trends check needs at least two periods before treatment, so it was skipped."
            )
            notes_id.append(
                "Pemeriksaan tren sejajar butuh paling sedikit dua periode sebelum perlakuan, jadi dilewati."
            )
        starts = sorted(
            {
                float(v)
                for v in sub.loc[(tr == 1) & (po == 1)].groupby(unit)[time].min().to_numpy()
                if _isnum(v)
            }
        )
        if starts:
            results.append(_staggered_result(starts))
    results.append(_few_clusters(fit.n_clusters))
    return EstimateReport(
        title=f"Checks for this design (n = {fit.nobs})",
        results=results,
        notes=notes,
        notes_id=notes_id,
        model="Difference-in-differences",
        model_id="Difference-in-differences (selisih dari selisih)",
        about=(
            "Compares how much the outcome changed for treated units with how much it changed for untreated "
            "units over the same time. The untreated change shows what would have happened without the "
            "treatment."
        ),
        about_id=(
            "Membandingkan seberapa besar hasil berubah pada unit yang diberi perlakuan dengan perubahan pada unit "
            "yang tidak diberi perlakuan dalam waktu yang sama. Perubahan pada kelompok tanpa perlakuan "
            "menunjukkan apa yang akan terjadi tanpa perlakuan."
        ),
        reading=(
            "The estimate is the extra change in the treated group. It is causal only if both groups would have "
            "moved in parallel without the treatment (see the parallel-trends check)."
        ),
        reading_id=(
            "Estimasinya adalah perubahan tambahan pada kelompok perlakuan. Itu bersifat sebab-akibat hanya jika "
            "kedua kelompok akan bergerak sejajar tanpa perlakuan (lihat pemeriksaan tren sejajar)."
        ),
        fit=fit_en,
        fit_id=fit_id,
        coefficients=coefs,
        estimates={"att": att, **{k: v for k, v in est.items() if k != "estimate"}, "simple_did": simple},
        tables={"means": means},
        fitted=fit,
    )


def _isnum(v) -> bool:
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _nested(unit: np.ndarray, cluster: np.ndarray) -> bool:
    """True if every unit sits inside a single cluster."""
    frame = pd.DataFrame({"u": unit, "c": cluster})
    return bool((frame.groupby("u")["c"].nunique() <= 1).all())


def _linear_pretrend(sub, y, tr, po, unit, time, clus, alpha) -> Result | None:
    """Test a different linear trend for treated units in the periods before treatment."""
    pre = po == 0
    times = pd.to_numeric(sub.loc[pre, time], errors="coerce")
    if times.isna().any() or times.nunique() < 2:
        return None
    t_c = times - times.mean()
    x = pd.DataFrame({"const": 1.0, "treated:trend": tr[pre] * t_c}, index=times.index)
    fe = [sub.loc[pre, unit].to_numpy(), sub.loc[pre, time].to_numpy()]
    cl = clus[pre.to_numpy()] if clus is not None else None
    nested = sub.loc[pre, unit].nunique() - 1 if cl is not None and _nested(fe[0], cl) else 0
    fit = fit_ols(y[pre].to_numpy(float), x, fe=fe, cluster=cl, nested_k=nested)
    f, p, q = fit.wald(["treated:trend"])
    r = _pretrend_result(f, p, q, alpha, ("linear trend test", "uji tren linear"))
    r.details["trend_gap"] = fit.row("treated:trend", alpha)
    return r


def event_study(
    data,
    outcome: str,
    unit: str,
    time: str,
    treat_time: str,
    window: tuple[int, int] = (-4, 4),
    reference: int = -1,
    covariates: list[str] | None = None,
    cluster: str | None = None,
    bin_ends: bool = True,
    alpha: float = 0.05,
) -> EstimateReport:
    """Event study: the effect period by period around the start of treatment.

    Parameters
    ----------
    data : DataFrame
        One row per unit and period.
    outcome, unit, time : str
        Outcome, unit and period columns. ``time`` must be numbers (years,
        months or period counts).
    treat_time : str
        The period each unit starts treatment; empty (NaN) for units that are
        never treated, which serve as controls.
    window : (int, int), default (-4, 4)
        Periods before and after the start to estimate.
    reference : int, default -1
        The period the others are compared with (usually the last one before
        treatment).
    covariates : list of str, optional
    cluster : str, optional
        Defaults to ``unit``.
    bin_ends : bool, default True
        Fold periods outside the window into the end points, so they do not
        end up in the reference group.
    alpha : float, default 0.05

    Returns
    -------
    EstimateReport
        ``.tables["event_study"]`` has one row per relative period with the
        estimate, CI and p-value. ``report.plot()`` draws them. Checks: the
        joint test of the periods before treatment (parallel pre-trends),
        staggered timing and number of clusters.

    Notes
    -----
    A two-way fixed effects regression with relative-period dummies, the
    model of R's ``feols(y ~ i(rel, ref = -1) | unit + time, cluster = ~unit)``.
    Estimates and clustered standard errors are checked against R (``lm`` with
    unit and period dummies and ``sandwich::vcovCL`` with fixest's correction).
    With staggered timing and effects that differ by start date, use the
    Sun and Abraham (2021) or Callaway and Sant'Anna (2021) estimators.
    """
    alpha = check_alpha(alpha)
    lo, hi = int(window[0]), int(window[1])
    if not lo <= reference <= hi or lo >= 0 or hi < 0:
        raise ValueError(
            "event_study(): window must run from a negative period to a period of 0 or more, with the reference "
            f"period inside it; got window={window}, reference={reference}."
        )
    covariates = list(covariates or [])
    need_frame(data, "event_study")
    need_columns(data, [outcome, unit, time, treat_time, cluster, *covariates], "event_study")
    keep = [outcome, unit, time, cluster, *covariates]
    sub = data.dropna(subset=[c for c in dict.fromkeys(keep) if c is not None]).copy()
    tt = pd.to_numeric(sub[time], errors="coerce")
    if tt.isna().any():
        raise ValueError(f"event_study(): '{time}' must be numbers, such as years or period counts.")
    start = pd.to_numeric(sub[treat_time], errors="coerce")
    if start.notna().sum() == 0:
        raise ValueError(f"event_study(): no unit has a start time in '{treat_time}', so nobody is treated.")
    rel = tt - start
    if not ((rel.dropna() % 1) == 0).all():
        raise ValueError("event_study(): times and start times must be whole periods.")
    if bin_ends:
        rel = rel.clip(lower=lo, upper=hi)
    periods = [k for k in range(lo, hi + 1) if k != reference]
    cols = {}
    for k in periods:
        cols[f"rel{k}"] = ((rel == k) & start.notna()).astype(float)
    x = pd.concat(
        [pd.Series(1.0, index=sub.index, name="const"), pd.DataFrame(cols, index=sub.index)], axis=1
    )
    x = pd.concat([x, _covariates(sub, covariates, "event_study")], axis=1)
    clus = sub[cluster or unit].to_numpy()
    nested = sub[unit].nunique() - 1 if _nested(sub[unit].to_numpy(), clus) else 0
    y = pd.to_numeric(sub[outcome], errors="coerce")
    if y.isna().any():
        raise ValueError(f"event_study(): '{outcome}' must be numbers.")
    fit = fit_ols(
        y.to_numpy(float), x, fe=[sub[unit].to_numpy(), tt.to_numpy()], cluster=clus, nested_k=nested
    )
    rows = []
    for k in range(lo, hi + 1):
        if k == reference:
            rows.append(
                {"period": k, "estimate": 0.0, "se": 0.0, "low": 0.0, "high": 0.0, "p_value": np.nan, "n": 0}
            )
            continue
        name = f"rel{k}"
        n_k = int(x[name].sum())
        if n_k == 0 or not np.isfinite(fit.params[fit.names.index(name)]):
            rows.append(
                {
                    "period": k,
                    "estimate": np.nan,
                    "se": np.nan,
                    "low": np.nan,
                    "high": np.nan,
                    "p_value": np.nan,
                    "n": n_k,
                }
            )
            continue
        r = fit.row(name, alpha)
        rows.append(
            {
                "period": k,
                "estimate": r["estimate"],
                "se": r["se"],
                "low": r["low"],
                "high": r["high"],
                "p_value": r["p_value"],
                "n": n_k,
            }
        )
    table = pd.DataFrame(rows)
    good = table.dropna(subset=["estimate"])
    pre_names = [f"rel{k}" for k in good.period if k < 0 and k != reference]
    post_rows = good[good.period >= 0]
    results: list[Result] = []
    notes, notes_id = [], []
    if pre_names:
        f, p, q = fit.wald(pre_names)
        results.append(
            _pretrend_result(f, p, q, alpha, ("joint test of leads", "uji gabungan periode sebelum"))
        )
    else:
        notes.append(
            "No periods before treatment besides the reference, so parallel pre-trends could not be tested."
        )
        notes_id.append(
            "Tidak ada periode sebelum perlakuan selain acuan, jadi tren sejajar tidak bisa diuji."
        )
    starts = sorted({float(v) for v in start.dropna().unique()})
    results.append(_staggered_result(starts))
    results.append(_few_clusters(fit.n_clusters))
    level = ci_level(alpha)
    coefs = []
    for _, r in good.iterrows():
        if r.period == reference:
            continue
        when = f"{int(r.period)} period(s) {'after' if r.period >= 0 else 'before'} the start"
        when_id = f"{abs(int(r.period))} periode {'sesudah' if r.period >= 0 else 'sebelum'} mulai"
        if r.period == 0:
            when, when_id = "the first treated period", "periode pertama perlakuan"
        en = (
            f"Period {int(r.period)}: {format_number(r.estimate)} ({level}% CI {format_number(r.low)} to "
            f"{format_number(r.high)}), compared with period {reference}, at {when}."
        )
        id_ = (
            f"Periode {int(r.period)}: {format_number(r.estimate)} (CI {level}% {format_number(r.low)} sampai "
            f"{format_number(r.high)}), dibandingkan periode {reference}, pada {when_id}."
        )
        coefs.append(coef(f"period {int(r.period)}", r.estimate, r.low, r.high, r.p_value, alpha, (en, id_)))
    avg = float(post_rows.estimate.mean()) if not post_rows.empty else float("nan")
    fit_en = [
        f"{fit.nobs} rows, {fit.n_clusters} clusters, {int(start.dropna().groupby(sub[unit]).first().size)} treated "
        f"units. Average effect over periods 0 to {hi}: {format_number(avg)}.",
    ]
    fit_id = [
        f"{fit.nobs} baris, {fit.n_clusters} klaster, {int(start.dropna().groupby(sub[unit]).first().size)} unit "
        f"yang diberi perlakuan. Rata-rata efek pada periode 0 sampai {hi}: {format_number(avg)}.",
    ]
    if start.isna().sum() == 0:
        notes.append(
            "Every unit is treated at some point, so later-treated units act as controls for earlier ones. Effects "
            "far from the start are less reliable."
        )
        notes_id.append(
            "Semua unit diberi perlakuan pada suatu waktu, jadi unit yang belakangan menjadi kontrol bagi yang lebih "
            "awal. Efek yang jauh dari waktu mulai kurang andal."
        )
    return EstimateReport(
        title=f"Checks for this event study (n = {fit.nobs})",
        results=results,
        notes=notes,
        notes_id=notes_id,
        model="Event study (difference-in-differences by period)",
        model_id="Event study (difference-in-differences per periode)",
        about=(
            "Estimates the effect separately for each period before and after treatment starts. Periods before "
            "the start should show no effect; if they do, the groups were not moving in parallel."
        ),
        about_id=(
            "Mengestimasi efek secara terpisah untuk tiap periode sebelum dan sesudah perlakuan dimulai. Periode "
            "sebelum mulai seharusnya tidak menunjukkan efek; jika ada, kelompoknya tidak bergerak sejajar."
        ),
        reading=(
            f"Each number is the gap between treated and control units in that period, compared with the gap in "
            f"period {reference}."
        ),
        reading_id=(
            f"Tiap angka adalah selisih antara unit perlakuan dan kontrol pada periode itu, dibandingkan dengan "
            f"selisih pada periode {reference}."
        ),
        fit=fit_en,
        fit_id=fit_id,
        coefficients=coefs,
        estimates={"average_post": avg},
        tables={"event_study": table},
        fitted=fit,
        plot_data={"kind": "event_study", "reference": reference},
    )


__all__ = ["did", "event_study", "OLSFit"]
