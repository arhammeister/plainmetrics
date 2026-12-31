"""Propensity score matching and weighting, with balance checks that explain themselves.

:func:`match` estimates each case's chance of being treated (the propensity
score) from the covariates, then either pairs every treated case with the
most similar untreated case (nearest-neighbour matching) or weights the cases
(inverse probability weighting). It reports how well the groups are balanced
before and after, checks overlap, and estimates the effect.

Matches R's ``MatchIt::matchit(method = "nearest")`` (greedy 1:k matching on
the propensity score, largest score first, optional caliper in standard
deviations) and its ``summary()`` balance table, and the effect estimated as
``lm(y ~ treat, weights = weights)`` with standard errors clustered on the
matched pairs (``sandwich::vcovCL``) or, for weighting, robust HC1 errors.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ._compat import check_alpha
from ._estimate import EstimateReport, as_binary, bi_result, ci_level, coef, need_columns, need_frame
from ._ols import fit_ols
from ._result import Result, format_number, p_phrase

_SMD_LIMIT = 0.1


def _design(data: pd.DataFrame, covariates: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Covariates for the propensity model (one level dropped) and for balance (every level)."""
    sub = data[covariates]
    cat = [
        c
        for c in covariates
        if not pd.api.types.is_numeric_dtype(sub[c]) or pd.api.types.is_bool_dtype(sub[c])
    ]
    model_x = pd.get_dummies(sub, columns=cat, drop_first=True, dtype=float, prefix_sep="")
    bal_x = pd.get_dummies(sub, columns=cat, drop_first=False, dtype=float, prefix_sep="")
    return model_x.astype(float), bal_x.astype(float)


def _propensity(t: np.ndarray, x: pd.DataFrame) -> np.ndarray:
    import statsmodels.api as sm

    exog = sm.add_constant(x.to_numpy(float), has_constant="add")
    try:
        res = sm.GLM(t, exog, family=sm.families.Binomial()).fit()
    except Exception as err:  # noqa: BLE001
        raise ValueError(f"match(): the propensity score model could not be fitted: {err}") from err
    ps = np.asarray(res.fittedvalues, float)
    if np.any(ps < 1e-8) or np.any(ps > 1 - 1e-8):
        raise ValueError(
            "match(): some cases have a propensity score of almost exactly 0 or 1, so the covariates predict "
            "treatment perfectly (no overlap). Drop or merge the covariate that separates the groups."
        )
    return ps


def _is_binary(v: np.ndarray) -> bool:
    return set(np.unique(v)) <= {0.0, 1.0}


def _wmean(v, w):
    return float(np.sum(v * w) / np.sum(w))


def _wvar(v, w):
    """Weighted variance with the reliability-weights correction, as MatchIt and cobalt use."""
    m = _wmean(v, w)
    s = np.sum(w)
    return float(np.sum(w * (v - m) ** 2) * s / (s * s - np.sum(w * w)))


def balance_table(x: pd.DataFrame, t: np.ndarray, w: np.ndarray, estimand: str) -> pd.DataFrame:
    """Means, standardised mean differences and variance ratios per covariate."""
    rows = []
    tr, co = t == 1, t == 0
    for c in x.columns:
        v = x[c].to_numpy(float)
        binary = _is_binary(v)
        if binary:
            pt, pc = v[tr].mean(), v[co].mean()
            sd_t, sd_c = math.sqrt(pt * (1 - pt)), math.sqrt(pc * (1 - pc))
        else:
            sd_t, sd_c = v[tr].std(ddof=1), v[co].std(ddof=1)
        denom = sd_t if estimand == "ATT" else math.sqrt((sd_t**2 + sd_c**2) / 2)
        mt, mc = _wmean(v[tr], w[tr]), _wmean(v[co], w[co])
        smd = (mt - mc) / denom if denom > 0 else float("nan")
        vr = float("nan") if binary else _wvar(v[tr], w[tr]) / _wvar(v[co], w[co])
        rows.append({"covariate": c, "mean_treated": mt, "mean_control": mc, "smd": smd, "var_ratio": vr})
    return pd.DataFrame(rows)


def _nearest(ps: np.ndarray, t: np.ndarray, ratio: int, caliper: float | None, replace: bool):
    """Greedy nearest-neighbour matching on the propensity score, largest score first."""
    treated = np.where(t == 1)[0]
    controls = np.where(t == 0)[0]
    order = treated[np.argsort(-ps[treated], kind="stable")]
    available = np.ones(controls.size, dtype=bool)
    weights = np.zeros(t.size)
    subclass = np.full(t.size, -1)
    cal = None if caliper is None else caliper * np.std(ps, ddof=1)
    pair = 0
    use_count = np.zeros(controls.size)
    for i in order:
        picked = []
        for _ in range(ratio):
            dist = np.abs(ps[controls] - ps[i])
            if not replace:
                dist = np.where(available, dist, np.inf)
            # Exact ties in the score (identical covariates) go to the earlier row.
            j = int(np.argmin(dist))
            if not np.isfinite(dist[j]) or (cal is not None and dist[j] > cal):
                break
            picked.append(j)
            if not replace:
                available[j] = False
        if not picked:
            continue
        weights[i] = 1.0
        subclass[i] = pair
        for j in picked:
            use_count[j] += 1.0 / len(picked)
            subclass[controls[j]] = pair if not replace else subclass[controls[j]]
        pair += 1
    weights[controls] = use_count
    if replace:
        subclass[:] = -1
    # MatchIt scales control weights so they sum to the number of matched controls.
    n_ctrl = np.sum(weights[controls] > 0)
    if n_ctrl:
        weights[controls] *= n_ctrl / weights[controls].sum()
    return weights, subclass


def match(
    data,
    treatment: str,
    covariates: list[str],
    outcome: str | None = None,
    method: str = "nearest",
    estimand: str = "ATT",
    ratio: int = 1,
    caliper: float | None = None,
    replace: bool = False,
    alpha: float = 0.05,
) -> EstimateReport:
    """Propensity score matching or weighting, with balance and overlap checks.

    Parameters
    ----------
    data : DataFrame
    treatment : str
        1 for treated cases, 0 for the others.
    covariates : list of str
        Variables measured before treatment that affect both treatment and
        outcome. Text columns become dummies.
    outcome : str, optional
        If given, the effect of the treatment on it is estimated.
    method : {"nearest", "weighting"}, default "nearest"
        "nearest" pairs each treated case with its closest control(s).
        "weighting" uses inverse probability weights.
    estimand : {"ATT", "ATE"}, default "ATT"
        Effect on the treated, or on everyone. Nearest-neighbour matching
        gives the ATT only.
    ratio : int, default 1
        Controls per treated case (nearest matching).
    caliper : float, optional
        Largest allowed gap in propensity score, in standard deviations of
        the score (0.2 is common; Austin, 2011). Treated cases with no control
        that close stay unmatched.
    replace : bool, default False
        Let one control be matched to several treated cases.
    alpha : float, default 0.05

    Returns
    -------
    EstimateReport
        ``.tables["balance"]`` has means, standardised mean differences and
        variance ratios before and after. ``.estimates`` has the effect,
        standard error and confidence interval when ``outcome`` is given, and
        ``.tables["matched"]`` the data with ``weights`` and ``propensity``.

    Notes
    -----
    The standard errors treat the propensity score as known, as MatchIt's
    guidance does; they ignore the small extra uncertainty from estimating it.
    When several controls have exactly the same score (identical covariates),
    which of them is paired with which treated case can differ from MatchIt,
    whose choice there depends on rounding. The matched set, balance and
    effect are the same; the pair-clustered standard error can differ slightly.
    """
    alpha = check_alpha(alpha)
    need_frame(data, "match")
    covariates = list(covariates)
    if not covariates:
        raise ValueError("match(): give at least one covariate.")
    need_columns(data, [treatment, outcome, *covariates], "match")
    if method not in ("nearest", "weighting"):
        raise ValueError("method must be 'nearest' or 'weighting'.")
    if estimand not in ("ATT", "ATE"):
        raise ValueError("estimand must be 'ATT' or 'ATE'.")
    if method == "nearest" and estimand != "ATT":
        raise ValueError("Nearest-neighbour matching estimates the ATT; use method='weighting' for the ATE.")
    if int(ratio) != ratio or ratio < 1:
        raise ValueError("ratio must be a whole number of 1 or more.")
    if caliper is not None and caliper <= 0:
        raise ValueError("caliper must be above 0 (in standard deviations of the propensity score).")
    sub = data[[c for c in dict.fromkeys([treatment, outcome, *covariates]) if c is not None]].dropna()
    dropped = len(data) - len(sub)
    t = as_binary(sub[treatment], treatment, "match").to_numpy(float)
    if t.sum() == 0 or t.sum() == t.size:
        raise ValueError("match(): both treated (1) and untreated (0) cases are needed.")
    model_x, bal_x = _design(sub, covariates)
    ps = _propensity(t, model_x)
    if method == "nearest":
        w, subclass = _nearest(ps, t, int(ratio), caliper, replace)
        if not replace and (t == 0).sum() < (t == 1).sum() * ratio:
            pass  # some treated cases will stay unmatched; reported below
    else:
        subclass = np.full(t.size, -1)
        if estimand == "ATT":
            w = np.where(t == 1, 1.0, ps / (1 - ps))
        else:
            w = np.where(t == 1, 1 / ps, 1 / (1 - ps))
    bal_x = pd.concat([pd.Series(ps, index=bal_x.index, name="propensity score"), bal_x], axis=1)
    before = balance_table(bal_x, t, np.ones_like(t), estimand)
    used = w > 0
    after = balance_table(bal_x[used], t[used], w[used], estimand)
    balance = before.merge(after, on="covariate", suffixes=("_before", "_after"))
    results = [_balance_result(balance, method)]
    results.append(_overlap_result(ps, t, w, method, estimand))
    n_tr = int((t == 1).sum())
    n_tr_matched = int(((t == 1) & used).sum())
    estimates: dict = {
        "n_treated": n_tr,
        "n_treated_used": n_tr_matched,
        "n_control_used": int(((t == 0) & used).sum()),
    }
    coefs = []
    level = ci_level(alpha)
    fit_en = [
        f"{n_tr} treated and {int((t == 0).sum())} untreated cases. Propensity scores from a logistic regression on "
        f"{len(covariates)} covariates.",
    ]
    fit_id = [
        f"{n_tr} kasus perlakuan dan {int((t == 0).sum())} kasus tanpa perlakuan. Skor propensitas dari regresi "
        f"logistik pada {len(covariates)} kovariat.",
    ]
    if method == "nearest":
        ctrl = int(((t == 0) & used).sum())
        fit_en.append(f"Matched {n_tr_matched} of {n_tr} treated cases to {ctrl} controls.")
        fit_id.append(f"{n_tr_matched} dari {n_tr} kasus perlakuan dipasangkan dengan {ctrl} kontrol.")
        if n_tr_matched < n_tr:
            results.append(_unmatched_result(n_tr - n_tr_matched, n_tr))
    else:
        ess = {g: float(w[t == g].sum() ** 2 / np.sum(w[t == g] ** 2)) for g in (0, 1)}
        estimates["ess_control"] = ess[0]
        estimates["ess_treated"] = ess[1]
        fit_en.append(
            f"Effective sample size after weighting: {format_number(ess[1], 0)} treated, {format_number(ess[0], 0)} "
            "untreated (lower than the real count when some weights are large)."
        )
        fit_id.append(
            f"Ukuran sampel efektif setelah pembobotan: {format_number(ess[1], 0)} perlakuan, "
            f"{format_number(ess[0], 0)} tanpa perlakuan (lebih kecil dari jumlah sebenarnya bila ada bobot yang "
            "besar)."
        )
    if outcome is not None:
        y = pd.to_numeric(sub[outcome], errors="coerce")
        if y.isna().any():
            raise ValueError(f"match(): '{outcome}' must be numbers.")
        keep = used
        x = pd.DataFrame({"const": 1.0, "treatment": t[keep]})
        clus = subclass[keep] if (method == "nearest" and not replace) else None
        fit = fit_ols(y.to_numpy(float)[keep], x, cluster=clus, weights=w[keep])
        if clus is None:
            # HC1 robust errors, t with n - k degrees of freedom (as sandwich::vcovHC(type = "HC1")).
            pass
        est = fit.row("treatment", alpha)
        estimates.update(
            {
                "effect": est["estimate"],
                "se": est["se"],
                "p_value": est["p_value"],
                "low": est["low"],
                "high": est["high"],
            }
        )
        what = "effect on the treated (ATT)" if estimand == "ATT" else "average effect (ATE)"
        what_id = "efek pada yang diberi perlakuan (ATT)" if estimand == "ATT" else "efek rata-rata (ATE)"
        ev = "clear" if est["p_value"] < alpha else "not clear"
        ev_id = "jelas" if est["p_value"] < alpha else "tidak jelas"
        en = (
            f"The {what} on {outcome} is {format_number(est['estimate'])} ({level}% CI {format_number(est['low'])} to "
            f"{format_number(est['high'])}); the evidence is {ev} ({p_phrase(est['p_value'])})."
        )
        id_ = (
            f"{what_id[0].upper() + what_id[1:]} terhadap {outcome} adalah {format_number(est['estimate'])} (CI {level}% "
            f"{format_number(est['low'])} sampai {format_number(est['high'])}); buktinya {ev_id} "
            f"({p_phrase(est['p_value'])})."
        )
        coefs.append(
            coef(
                "treatment",
                est["estimate"],
                est["low"],
                est["high"],
                est["p_value"],
                alpha,
                (en, id_),
                est["estimate"],
                estimand,
            )
        )
    matched = sub.assign(propensity=ps, weights=w, subclass=np.where(subclass >= 0, subclass, np.nan))
    notes, notes_id = [], []
    if dropped:
        notes.append(f"{dropped} rows with missing values were left out.")
        notes_id.append(f"{dropped} baris dengan nilai kosong tidak dipakai.")
    label = (
        "Propensity score matching (nearest neighbour)"
        if method == "nearest"
        else "Inverse probability weighting"
    )
    label_id = (
        "Pencocokan skor propensitas (nearest neighbour)"
        if method == "nearest"
        else "Pembobotan inverse probability"
    )
    return EstimateReport(
        title="Checks for this matching" if method == "nearest" else "Checks for this weighting",
        results=results,
        notes=notes,
        notes_id=notes_id,
        model=label,
        model_id=label_id,
        about=(
            "Makes the treated and untreated groups alike on the covariates, so that comparing their outcomes is "
            "closer to a fair test. It can only balance what was measured."
        ),
        about_id=(
            "Membuat kelompok perlakuan dan tanpa perlakuan serupa dalam kovariat, sehingga membandingkan hasilnya "
            "lebih mendekati uji yang adil. Cara ini hanya bisa menyeimbangkan apa yang diukur."
        ),
        reading=(
            "A standardised mean difference (SMD) under 0.1 means a covariate is well balanced. The effect is "
            "causal only if no unmeasured cause affects both treatment and outcome."
        ),
        reading_id=(
            "Selisih rata-rata terstandar (SMD) di bawah 0,1 berarti kovariat sudah seimbang. Efeknya bersifat "
            "sebab-akibat hanya jika tidak ada sebab tak terukur yang memengaruhi perlakuan dan hasil sekaligus."
        ),
        fit=fit_en,
        fit_id=fit_id,
        coefficients=coefs,
        estimates=estimates,
        tables={"balance": balance, "matched": matched},
        plot_data={"kind": "balance"},
    )


def _balance_result(balance: pd.DataFrame, method: str) -> Result:
    cov = balance[balance.covariate != "propensity score"]
    worst = cov.loc[cov.smd_after.abs().idxmax()]
    bad = cov[cov.smd_after.abs() > _SMD_LIMIT]
    before_bad = int((cov.smd_before.abs() > _SMD_LIMIT).sum())
    problem = not bad.empty
    if problem:
        names = ", ".join(bad.covariate.astype(str).tolist()[:6])
        verdict = (
            f"{len(bad)} covariate(s) are still not balanced (SMD above 0.1): {names}.",
            f"{len(bad)} kovariat masih belum seimbang (SMD di atas 0,1): {names}.",
        )
        meaning = (
            "The groups still differ on these covariates, so part of any difference in outcomes may come from them "
            "rather than from the treatment.",
            "Kelompok masih berbeda pada kovariat ini, sehingga sebagian perbedaan hasil mungkin berasal dari "
            "kovariat tersebut, bukan dari perlakuan.",
        )
        nxt = (
            "Try a caliper (caliper=0.2), more controls per case, weighting, or add squares or interactions of these "
            "covariates. You can also adjust for them in the outcome model.",
            "Coba caliper (caliper=0.2), lebih banyak kontrol per kasus, pembobotan, atau tambahkan kuadrat atau "
            "interaksi kovariat ini. Anda juga bisa mengendalikannya dalam model hasil.",
        )
    else:
        verdict = (
            f"All covariates are balanced after {'matching' if method == 'nearest' else 'weighting'} (largest SMD "
            f"{format_number(abs(worst.smd_after))}, for {worst.covariate}); {before_bad} were unbalanced before.",
            f"Semua kovariat seimbang setelah {'pencocokan' if method == 'nearest' else 'pembobotan'} (SMD terbesar "
            f"{format_number(abs(worst.smd_after))}, pada {worst.covariate}); sebelumnya {before_bad} tidak seimbang.",
        )
        meaning = (
            "The groups now look alike on everything measured, which supports a fair comparison.",
            "Kelompok kini tampak serupa pada semua yang diukur, yang mendukung perbandingan yang adil.",
        )
        nxt = (
            "Report the balance table (report.tables['balance']) with the effect.",
            "Laporkan tabel keseimbangan (report.tables['balance']) bersama efeknya.",
        )
    return bi_result(
        test=(
            "Covariate balance (standardised mean differences)",
            "Keseimbangan kovariat (selisih rata-rata terstandar)",
        ),
        key="balance",
        checks=(
            "Whether the groups look alike on each covariate after the adjustment. An absolute SMD under 0.1 is the "
            "usual bar (Austin, 2009).",
            "Apakah kelompok tampak serupa pada tiap kovariat setelah penyesuaian. SMD mutlak di bawah 0,1 adalah "
            "batas yang lazim (Austin, 2009).",
        ),
        statistic=float(abs(worst.smd_after)),
        p_value=None,
        alpha=None,
        problem=problem,
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        outcome="unbalanced" if problem else "balanced",
        statistic_name="largest |SMD|",
        details={"unbalanced": bad.covariate.tolist(), "before_unbalanced": before_bad},
    )


def _overlap_result(ps, t, w, method, estimand) -> Result:
    lo_c, hi_c = ps[t == 0].min(), ps[t == 0].max()
    lo_t, hi_t = ps[t == 1].min(), ps[t == 1].max()
    outside = int(np.sum((t == 1) & ((ps > hi_c) | (ps < lo_c))))
    if estimand == "ATE":
        outside += int(np.sum((t == 0) & ((ps > hi_t) | (ps < lo_t))))
    share_max = float(w.max() / w[w > 0].sum()) if np.any(w > 0) else 0.0
    extreme = method == "weighting" and share_max > 0.05
    problem = outside > 0 or extreme
    if extreme:
        verdict = (
            f"Some weights are very large: one case carries {100 * share_max:.0f}% of the total weight.",
            f"Beberapa bobot sangat besar: satu kasus membawa {100 * share_max:.0f}% dari total bobot.",
        )
        meaning = (
            "A few cases with scores near 0 or 1 dominate the estimate, which makes it unstable.",
            "Beberapa kasus dengan skor mendekati 0 atau 1 mendominasi estimasi, sehingga hasilnya tidak stabil.",
        )
        nxt = (
            "Trim the sample to scores between 0.1 and 0.9 (Crump et al., 2009), or use matching or overlap weights.",
            "Pangkas sampel ke skor antara 0,1 dan 0,9 (Crump dkk., 2009), atau gunakan pencocokan atau bobot overlap.",
        )
    elif outside:
        verdict = (
            f"{outside} case(s) have propensity scores outside the range of the other group.",
            f"{outside} kasus memiliki skor propensitas di luar rentang kelompok lainnya.",
        )
        meaning = (
            "For these cases there is no similar case in the other group, so their effect is guessed rather than "
            "seen.",
            "Untuk kasus-kasus ini tidak ada kasus serupa di kelompok lain, sehingga efeknya ditebak, bukan dilihat.",
        )
        nxt = (
            "Use a caliper (for example caliper=0.2) to drop them, and say so in the write-up.",
            "Gunakan caliper (misalnya caliper=0.2) untuk mengeluarkannya, dan sebutkan dalam laporan.",
        )
    else:
        verdict = (
            "The propensity scores of the two groups overlap well.",
            "Skor propensitas kedua kelompok saling tumpang tindih dengan baik.",
        )
        meaning = (
            "Every case has comparable cases in the other group.",
            "Setiap kasus memiliki kasus pembanding di kelompok lain.",
        )
        nxt = ("No change needed for this issue.", "Tidak perlu perubahan untuk masalah ini.")
    return bi_result(
        test=(
            "Overlap of propensity scores (common support)",
            "Tumpang tindih skor propensitas (common support)",
        ),
        key="overlap",
        checks=(
            "Whether treated and untreated cases have similar chances of treatment, so each has a fair comparison.",
            "Apakah kasus perlakuan dan tanpa perlakuan memiliki peluang perlakuan yang mirip, sehingga masing-masing "
            "punya pembanding yang adil.",
        ),
        statistic=float(outside),
        p_value=None,
        alpha=None,
        problem=problem,
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        outcome="extreme" if extreme else ("outside" if outside else "ok"),
        statistic_name="cases outside",
        details={
            "control_range": [float(lo_c), float(hi_c)],
            "treated_range": [float(lo_t), float(hi_t)],
            "largest_weight_share": share_max,
        },
    )


def _unmatched_result(k: int, n: int) -> Result:
    return bi_result(
        test=("Treated cases left unmatched", "Kasus perlakuan yang tidak mendapat pasangan"),
        key="unmatched",
        checks=(
            "How many treated cases found no control within the caliper.",
            "Berapa banyak kasus perlakuan yang tidak menemukan kontrol dalam caliper.",
        ),
        statistic=float(k),
        p_value=None,
        alpha=None,
        problem=True,
        verdict=(
            f"{k} of {n} treated cases had no close enough control and were left out.",
            f"{k} dari {n} kasus perlakuan tidak punya kontrol yang cukup dekat dan tidak dipakai.",
        ),
        meaning=(
            "The effect now describes only the treated cases that could be matched, which may differ from all "
            "treated cases.",
            "Efeknya kini hanya menggambarkan kasus perlakuan yang berhasil dipasangkan, yang bisa berbeda dari "
            "semua kasus perlakuan.",
        ),
        next_step=(
            "Say in the write-up who was left out and compare them with those matched.",
            "Sebutkan dalam laporan siapa yang tidak dipakai dan bandingkan dengan yang dipasangkan.",
        ),
        outcome="unmatched",
        statistic_name="unmatched",
        details={"unmatched": k, "treated": n},
    )
