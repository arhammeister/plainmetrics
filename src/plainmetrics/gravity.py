"""Poisson pseudo-maximum likelihood (PPML) for gravity models and other
non-negative outcomes, with checks that explain themselves.

:func:`ppml` fits ``E[y] = exp(X b + fixed effects)`` by Poisson
pseudo-maximum likelihood (Santos Silva & Tenreyro, 2006). It keeps zero
outcomes (zero trade between two countries is common and informative), does
not need the outcome to be a count, and with robust standard errors stays
valid whatever the spread. Fixed effects (for example exporter-year and
importer-year) enter as dummies; groups whose outcomes are all zero are
dropped first, as R's ``fixest::fepois`` does, because they carry no
information and can stop the fit from converging.

Coefficients and standard errors match R's ``glm(family = poisson)`` with
``sandwich`` clustered errors, using the small-sample correction of
``fixest`` (fixed effects nested in the clusters are left out of K).
"""

from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd
from scipy import stats

from ._compat import check_alpha
from ._estimate import EstimateReport, bi_result, ci_level, coef, need_columns, need_frame
from ._result import Result, format_number, p_phrase


def _sandwich(x: np.ndarray, resid: np.ndarray, mu: np.ndarray, cluster, nested_k: int):
    """Robust (or clustered) covariance of a Poisson fit."""
    bread = np.linalg.pinv((x * mu[:, None]).T @ x)
    score = x * resid[:, None]
    n, k = x.shape
    if cluster is not None:
        levels, g = np.unique(cluster, return_inverse=True)
        G = len(levels)
        s = np.zeros((G, k))
        np.add.at(s, g, score)
        meat = s.T @ s
        adj = G / (G - 1) * (n - 1) / (n - (k - nested_k))
        return adj * bread @ meat @ bread, int(G)
    meat = score.T @ score
    return n / (n - k) * bread @ meat @ bread, None


def ppml(
    formula: str,
    data,
    fixed_effects: list[str] | None = None,
    cluster: str | None = None,
    alpha: float = 0.05,
    checks: bool = True,
) -> EstimateReport:
    """Poisson pseudo-maximum likelihood (PPML), the standard estimator for gravity models.

    Parameters
    ----------
    formula : str
        For example ``"trade ~ np.log(distance) + contiguity + rta"``. The
        outcome must be 0 or more; it need not be whole numbers.
    data : DataFrame
    fixed_effects : list of str, optional
        Columns whose levels each get their own constant, for example
        ``["exporter_year", "importer_year"]`` or a country-pair column.
    cluster : str, optional
        Cluster the standard errors on this column (for example the country
        pair). Without it, robust (HC1) standard errors are used.
    alpha : float, default 0.05
    checks : bool, default True
        Runs the RESET test for the shape of the model and reports zeros and
        dropped groups.

    Returns
    -------
    EstimateReport
        Coefficients read as elasticities (for logged predictors) or as
        percentage changes, with confidence intervals. ``.fitted`` is the
        statsmodels GLM result.
    """
    import statsmodels.api as sm
    from patsy import dmatrices

    alpha = check_alpha(alpha)
    need_frame(data, "ppml")
    fixed_effects = list(fixed_effects or [])
    need_columns(data, [*fixed_effects, cluster], "ppml")
    if "~" not in formula:
        raise ValueError("ppml(): the formula needs an outcome, for example 'trade ~ np.log(distance)'.")
    try:
        y_df, x_df = dmatrices(formula, data, return_type="dataframe", NA_action="drop")
    except Exception as err:  # noqa: BLE001
        raise ValueError(f"ppml(): could not read the formula {formula!r}: {err}") from err
    rows = x_df.index
    extra = data.loc[rows, [*fixed_effects] + ([cluster] if cluster else [])]
    ok = extra.notna().all(axis=1)
    y_df, x_df, extra = y_df[ok], x_df[ok], extra[ok]
    y = y_df.iloc[:, 0].to_numpy(float)
    yname = str(y_df.columns[0])
    if np.any(y < 0):
        raise ValueError(f"ppml(): '{yname}' has negative values. PPML needs an outcome of 0 or more.")
    n0 = y.size
    # Drop fixed-effect groups whose outcomes are all zero (they carry no information).
    keep = np.ones(y.size, dtype=bool)
    changed = True
    while changed and fixed_effects:
        changed = False
        for fe in fixed_effects:
            codes = extra[fe].to_numpy()
            tot = pd.Series(y * keep).groupby(codes).transform("sum").to_numpy()
            drop = keep & (tot == 0)
            if drop.any():
                keep &= ~drop
                changed = True
    dropped_zero = int(n0 - keep.sum())
    y = y[keep]
    x_df = x_df[keep]
    extra = extra[keep]
    xs = [x_df]
    nested = 0
    for fe in fixed_effects:
        d = pd.get_dummies(extra[fe].astype(str), prefix=f"FE[{fe}]", drop_first=True, dtype=float)
        xs.append(d)
        if cluster and (extra.groupby(fe)[cluster].nunique() <= 1).all():
            nested += d.shape[1]
    X = pd.concat(xs, axis=1)
    names = list(x_df.columns)
    # Fixed effects can repeat information (for example exporter-year and importer-year share one level per
    # year). Keep the predictors, and keep only the fixed-effect columns that add something, as fixest does.
    from scipy.linalg import qr

    xp = X.iloc[:, : len(names)].to_numpy(float)
    xf = X.iloc[:, len(names) :].to_numpy(float)
    keep_cols = list(range(len(names)))
    if xf.shape[1]:
        resid_f = xf - xp @ np.linalg.lstsq(xp, xf, rcond=None)[0]
        _, r_, piv = qr(resid_f, mode="economic", pivoting=True)
        diag = np.abs(np.diag(r_))
        rank = int(np.sum(diag > max(diag.max(), 1.0) * 1e-10))
        keep_cols += sorted(len(names) + int(i) for i in piv[:rank])
        ones_f = np.column_stack([np.ones(len(xf)), xf])
        _, r1, p1 = qr(ones_f, mode="economic", pivoting=True)
        d1 = np.abs(np.diag(r1))
        base = ones_f[:, p1[: int(np.sum(d1 > d1.max() * 1e-10))]]
        lost = []
        for j, nm in enumerate(names):
            if nm == "Intercept":
                continue
            col = xp[:, j]
            res_j = col - base @ np.linalg.lstsq(base, col, rcond=None)[0]
            if np.linalg.norm(res_j) <= 1e-8 * max(np.linalg.norm(col - col.mean()), 1e-300):
                lost.append(nm)
        if lost:
            raise ValueError(
                f"ppml(): {lost} cannot be estimated because the fixed effects already explain them (for example "
                "a predictor that never changes within a country pair, with pair fixed effects). Drop them."
            )
        fe_dropped = xf.shape[1] - rank
        nested = max(0, nested - fe_dropped) if nested else 0
    X = X.iloc[:, keep_cols]
    mod = sm.GLM(y, X.to_numpy(float), family=sm.families.Poisson())
    try:
        res = mod.fit(tol=1e-12, maxiter=500)
    except Exception as err:  # noqa: BLE001
        raise ValueError(f"ppml(): the model did not converge: {err}") from err
    if not res.converged:
        raise ValueError(
            "ppml(): the model did not converge. A predictor may separate the zeros perfectly (Santos Silva & "
            "Tenreyro, 2010); look for a predictor or fixed effect that is only ever seen with zero outcomes."
        )
    xm = X.to_numpy(float)
    mu = np.asarray(res.fittedvalues, float)
    cov, G = _sandwich(xm, y - mu, mu, extra[cluster].to_numpy() if cluster else None, nested)
    b = np.asarray(res.params, float)[: len(names)]
    se = np.sqrt(np.diag(cov))[: len(names)]
    zq = stats.norm.ppf(1 - alpha / 2)
    pv = 2 * stats.norm.sf(np.abs(b / se))
    level = ci_level(alpha)
    coefs = []
    for nm, bi, si, pi in zip(names, b, se, pv, strict=True):
        if nm == "Intercept":
            continue
        lo, hi = bi - zq * si, bi + zq * si
        ev = "clear" if pi < alpha else "not clear"
        ev_id = "jelas" if pi < alpha else "tidak jelas"
        logged = re.match(r"^(?:np\.)?log\((.+)\)$", nm)
        if logged:
            en = (
                f"{nm}: elasticity {format_number(bi)} ({level}% CI {format_number(lo)} to {format_number(hi)}). A 1% "
                f"rise in {logged.group(1)} goes with a {format_number(abs(bi))}% {'rise' if bi >= 0 else 'fall'} in "
                f"{yname}; the evidence is {ev} ({p_phrase(pi)})."
            )
            id_ = (
                f"{nm}: elastisitas {format_number(bi)} (CI {level}% {format_number(lo)} sampai {format_number(hi)}). "
                f"Kenaikan 1% pada {logged.group(1)} sejalan dengan {'kenaikan' if bi >= 0 else 'penurunan'} "
                f"{format_number(abs(bi))}% pada {yname}; buktinya {ev_id} ({p_phrase(pi)})."
            )
            eff, eff_name = bi, "elasticity"
        else:
            pct = 100 * (math.exp(bi) - 1)
            unit = (
                "for this group compared with the reference" if "[T." in nm else "for each one-unit increase"
            )
            unit_id = (
                "untuk kelompok ini dibandingkan acuan" if "[T." in nm else "untuk setiap kenaikan satu unit"
            )
            en = (
                f"{nm}: {format_number(bi)} ({level}% CI {format_number(lo)} to {format_number(hi)}). The expected "
                f"{yname} is {abs(pct):.1f}% {'higher' if pct >= 0 else 'lower'} {unit}; the evidence is {ev} "
                f"({p_phrase(pi)})."
            )
            id_ = (
                f"{nm}: {format_number(bi)} (CI {level}% {format_number(lo)} sampai {format_number(hi)}). Nilai "
                f"harapan {yname} {abs(pct):.1f}% {'lebih tinggi' if pct >= 0 else 'lebih rendah'} {unit_id}; buktinya "
                f"{ev_id} ({p_phrase(pi)})."
            )
            eff, eff_name = pct, "percent change"
        coefs.append(coef(nm, bi, lo, hi, pi, alpha, (en, id_), eff, eff_name, se=si))
    zeros = float(np.mean(y == 0))
    dev = float(res.deviance)
    null = float(sm.GLM(y, np.ones((y.size, 1)), family=sm.families.Poisson()).fit().deviance)
    pr2 = 1 - dev / null if null > 0 else float("nan")
    se_kind = (
        (f"clustered by {cluster} ({G} clusters)", f"klaster menurut {cluster} ({G} klaster)")
        if cluster
        else ("robust (HC1)", "robust (HC1)")
    )
    fit_en = [
        f"{y.size} rows ({100 * zeros:.0f}% zeros), {len(fixed_effects)} set(s) of fixed effects. Standard errors "
        f"{se_kind[0]}.",
        f"Pseudo R-squared (share of deviance explained) = {format_number(pr2)}.",
    ]
    fit_id = [
        f"{y.size} baris ({100 * zeros:.0f}% nol), {len(fixed_effects)} set fixed effects. Standard error "
        f"{se_kind[1]}.",
        f"Pseudo R-kuadrat (porsi deviance yang dijelaskan) = {format_number(pr2)}.",
    ]
    notes, notes_id = [], []
    if dropped_zero:
        notes.append(
            f"{dropped_zero} rows were dropped because their fixed-effect group has only zero outcomes, which tells "
            "the model nothing (as fixest does)."
        )
        notes_id.append(
            f"{dropped_zero} baris dikeluarkan karena kelompok fixed effect-nya hanya berisi hasil nol, yang tidak "
            "memberi informasi apa pun (seperti fixest)."
        )
    results: list[Result] = []
    if checks:
        results.append(_reset(y, xm, res, cluster and extra[cluster].to_numpy(), nested, alpha))
    tables = {"coefficients": pd.DataFrame({"term": names, "coef": b, "se": se, "p_value": pv})}
    return EstimateReport(
        title=f"Checks for this model (n = {y.size})",
        results=results,
        notes=notes,
        notes_id=notes_id,
        model="Poisson pseudo-maximum likelihood (PPML)",
        model_id="Poisson pseudo-maximum likelihood (PPML)",
        about=(
            "Models the average outcome on a multiplying scale, like a log-linear model, but keeps the zeros and "
            "stays right when the spread of the outcome grows with its size. It is the standard way to estimate "
            "gravity models of trade (Santos Silva & Tenreyro, 2006)."
        ),
        about_id=(
            "Memodelkan rata-rata hasil pada skala perkalian, seperti model log-linear, tetapi tetap memakai nilai nol "
            "dan tetap tepat ketika sebaran hasil membesar seiring ukurannya. Ini cara baku mengestimasi model "
            "gravitasi perdagangan (Santos Silva & Tenreyro, 2006)."
        ),
        reading=(
            "For a logged predictor the coefficient is an elasticity: the % change in the outcome for a 1% change. "
            "Otherwise exp(b) - 1 is the % change for one unit. These are associations unless the design supports "
            "a causal reading."
        ),
        reading_id=(
            "Untuk prediktor yang di-log, koefisiennya adalah elastisitas: perubahan % hasil untuk perubahan 1%. "
            "Selain itu, exp(b) - 1 adalah perubahan % untuk satu unit. Ini asosiasi, kecuali desain mendukung "
            "tafsiran sebab-akibat."
        ),
        fit=fit_en,
        fit_id=fit_id,
        coefficients=coefs,
        estimates={
            "pseudo_r2": pr2,
            "zeros_share": zeros,
            "dropped_zero_groups": dropped_zero,
            "clusters": G,
        },
        tables=tables,
        fitted=res,
    )


def _reset(y, xm, res, cluster, nested, alpha) -> Result:
    """RESET test for PPML: does the squared linear index add anything? (Santos Silva & Tenreyro, 2006)."""
    import statsmodels.api as sm

    eta = xm @ np.asarray(res.params, float)
    x2 = np.column_stack([xm, eta**2])
    try:
        r2 = sm.GLM(y, x2, family=sm.families.Poisson()).fit(tol=1e-12, maxiter=500)
        mu = np.asarray(r2.fittedvalues, float)
        cov, _ = _sandwich(
            x2, y - mu, mu, cluster if cluster is not None and cluster is not False else None, nested
        )
        b = float(np.asarray(r2.params)[-1])
        s = float(math.sqrt(cov[-1, -1]))
        stat = (b / s) ** 2
        p = float(stats.chi2.sf(stat, 1))
    except Exception:  # noqa: BLE001
        stat, p = float("nan"), float("nan")
    problem = None if not np.isfinite(p) else p < alpha
    if problem is None:
        verdict = (
            "The RESET test could not be run on this model.",
            "Uji RESET tidak bisa dijalankan pada model ini.",
        )
        meaning = ("No verdict on the shape of the model.", "Tidak ada kesimpulan tentang bentuk model.")
        nxt = (
            "Check the model's shape by comparing alternative forms.",
            "Periksa bentuk model dengan membandingkan bentuk lain.",
        )
    elif problem:
        verdict = (
            f"The shape of the model looks wrong ({p_phrase(p)}, below {alpha:g}).",
            f"Bentuk model tampak keliru ({p_phrase(p)}, di bawah {alpha:g}).",
        )
        meaning = (
            "The squared prediction still explains the outcome, so a predictor may need a log, a square or an "
            "interaction, or an important variable is missing.",
            "Kuadrat prediksi masih menjelaskan hasil, jadi prediktor mungkin perlu di-log, dikuadratkan atau "
            "diinteraksikan, atau ada variabel penting yang hilang.",
        )
        nxt = (
            "Try logging distance-like predictors, add squares or interactions, or add fixed effects.",
            "Coba log-kan prediktor seperti jarak, tambahkan kuadrat atau interaksi, atau tambahkan fixed effects.",
        )
    else:
        verdict = (
            f"No clear sign that the shape of the model is wrong ({p_phrase(p)}, not below {alpha:g}).",
            f"Tidak ada tanda jelas bahwa bentuk model keliru ({p_phrase(p)}, tidak di bawah {alpha:g}).",
        )
        meaning = (
            "The predictors enter in a reasonable way.",
            "Prediktor masuk ke model dengan cara yang wajar.",
        )
        nxt = ("No change needed for this issue.", "Tidak perlu perubahan untuk masalah ini.")
    return bi_result(
        test=("RESET test for PPML (functional form)", "Uji RESET untuk PPML (bentuk fungsi)"),
        key="ppml_reset",
        checks=(
            "Whether the squared prediction adds anything to the model; if it does, the model's shape is off.",
            "Apakah kuadrat prediksi menambah sesuatu pada model; jika ya, bentuk modelnya meleset.",
        ),
        statistic=stat,
        p_value=None if not np.isfinite(p) else p,
        alpha=alpha,
        problem=problem,
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        outcome="unclear" if problem is None else ("wrong" if problem else "ok"),
        statistic_name="chi-squared",
        details={"df": 1},
    )
