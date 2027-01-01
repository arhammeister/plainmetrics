"""Diagnostic tests, agreement and benchmarks (added in 0.5.0).

For biomedical, clinical-lab, computer and industrial engineers:

- :func:`roc_curve`: how well a score (a lab value, a sensor reading, a model's
  output) separates two groups: ROC curve, AUC with DeLong confidence interval, the
  best cut-off (Youden) and two-curve comparison (DeLong test);
- :func:`diagnostic_test`: sensitivity, specificity, predictive values, likelihood
  ratios and accuracy from a 2 x 2 table, with exact (Clopper-Pearson) intervals;
- :func:`agreement`: Cohen's kappa (plain or weighted) for two raters or two methods;
- :func:`benchmark`: is system B faster than A? Ratio of geometric means with a
  confidence interval (for run times, latencies, energy use).

Numbers match R's ``pROC`` (``auc``, ``ci.auc``, ``roc.test``, ``coords``),
``binom.test`` and ``t.test`` on logs, and statsmodels' ``cohens_kappa``.
A/B tests on conversion rates use ``pm.two_proportions``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ._field_core import (
    FieldReport,
    Section,
    fmt,
    line,
    make_report,
    numbers,
    probability,
    problem,
    same_length,
)
from ._result import p_phrase

__all__ = ["agreement", "benchmark", "diagnostic_test", "roc_curve"]


def _groups(score: Any, truth: Any) -> tuple[np.ndarray, np.ndarray]:
    s = numbers(score, "score", drop_missing=False)
    y = np.asarray(truth).ravel()
    if y.size != s.size:
        same_length(score=s, truth=np.zeros(y.size))
    vals = pd.unique(pd.Series(y).dropna())
    if len(vals) != 2:
        raise problem(
            "truth must have exactly two groups (for example 0/1 or 'healthy'/'sick').",
            "truth harus tepat dua kelompok (misalnya 0/1 atau 'sehat'/'sakit').",
        )
    pos_label = 1 if set(vals) <= {0, 1} else sorted(vals, key=str)[-1]
    pos = y == pos_label
    if pos.sum() < 2 or (~pos).sum() < 2:
        raise problem(
            "Each group needs at least 2 cases.", "Setiap kelompok memerlukan paling sedikit 2 kasus."
        )
    return s[pos], s[~pos]


def _delong(cases: np.ndarray, controls: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """AUC and DeLong structural components (V10 for cases, V01 for controls)."""
    psi = (cases[:, None] > controls[None, :]).astype(float) + 0.5 * (cases[:, None] == controls[None, :])
    v10 = psi.mean(axis=1)
    v01 = psi.mean(axis=0)
    return float(psi.mean()), v10, v01


def _auc_var(v10: np.ndarray, v01: np.ndarray) -> float:
    return float(np.var(v10, ddof=1) / v10.size + np.var(v01, ddof=1) / v01.size)


def roc_curve(
    score: Any, truth: Any, other: Any = None, level: float = 0.95, higher_is_positive: bool | None = None
) -> FieldReport:
    """ROC curve and AUC: how well a score tells two groups apart.

    Parameters
    ----------
    score : array-like
        The measurement or predicted probability for each case.
    truth : array-like
        The true group of each case (0/1, or two labels; the later label in
        alphabetical order, or 1, counts as "positive").
    other : array-like, optional
        A second score for the same cases, to compare the two AUCs (paired
        DeLong test, as R's ``pROC::roc.test``).
    level : float, default 0.95
    higher_is_positive : bool, optional
        Whether higher scores mean "positive". Default: chosen from the data (as
        pROC's ``direction = "auto"``).

    Returns
    -------
    FieldReport
        ``.values``: ``auc``, ``lower``, ``upper``, ``best_cutoff``,
        ``sensitivity``, ``specificity`` (at the Youden cut-off); with ``other``,
        ``auc_other``, ``z`` and ``p_value``. ``.tables["roc"]`` has the curve.
    """
    level = probability(level, "level")
    cases, controls = _groups(score, truth)
    if higher_is_positive is None:
        higher_is_positive = bool(np.median(cases) >= np.median(controls))
    sgn = 1.0 if higher_is_positive else -1.0
    auc, v10, v01 = _delong(sgn * cases, sgn * controls)
    var = _auc_var(v10, v01)
    z = float(stats.norm.ppf(0.5 + level / 2))
    lo, hi = max(0.0, auc - z * np.sqrt(var)), min(1.0, auc + z * np.sqrt(var))
    allv = np.unique(np.concatenate([cases, controls]))
    cuts = (
        np.concatenate([[-np.inf], (allv[:-1] + allv[1:]) / 2, [np.inf]])
        if higher_is_positive
        else np.concatenate([[np.inf], (allv[::-1][:-1] + allv[::-1][1:]) / 2, [-np.inf]])
    )
    if higher_is_positive:
        sens = np.array([np.mean(cases >= c) for c in cuts])
        spec = np.array([np.mean(controls < c) for c in cuts])
    else:
        sens = np.array([np.mean(cases <= c) for c in cuts])
        spec = np.array([np.mean(controls > c) for c in cuts])
    roc = pd.DataFrame({"cutoff": cuts, "sensitivity": sens, "specificity": spec})
    j = sens + spec - 1
    best = int(np.argmax(j))
    values: dict[str, Any] = {
        "auc": auc,
        "se": float(np.sqrt(var)),
        "lower": lo,
        "upper": hi,
        "best_cutoff": float(cuts[best]),
        "sensitivity": float(sens[best]),
        "specificity": float(spec[best]),
        "youden": float(j[best]),
        "n_positive": int(cases.size),
        "n_negative": int(controls.size),
    }
    grade = (
        ("no better than a coin toss", "tidak lebih baik dari lempar koin")
        if auc < 0.6
        else (
            ("poor", "lemah")
            if auc < 0.7
            else (
                ("acceptable", "dapat diterima")
                if auc < 0.8
                else (("excellent", "sangat baik") if auc < 0.9 else ("outstanding", "luar biasa"))
            )
        )
    )
    lines = [
        line(
            "AUC = {auc} ({pct}% range {lo} to {hi}): {g_en}.",
            "AUC = {auc} (rentang {pct}%: {lo} sampai {hi}): {g_id}.",
            auc=fmt(auc),
            pct=int(round(100 * level)),
            lo=fmt(lo),
            hi=fmt(hi),
            g_en=grade[0],
            g_id=grade[1],
        ),
        line(
            "AUC is the chance that a random positive case scores {dir_en} than a random negative one.",
            "AUC adalah peluang kasus positif acak memiliki skor {dir_id} daripada kasus negatif acak.",
            dir_en="higher" if higher_is_positive else "lower",
            dir_id="lebih tinggi" if higher_is_positive else "lebih rendah",
        ),
        line(
            "Best cut-off (Youden) = {c}: sensitivity {se}, specificity {sp}. Move the cut-off if missing a positive costs more than a false alarm.",
            "Batas terbaik (Youden) = {c}: sensitivitas {se}, spesifisitas {sp}. Geser batas jika melewatkan kasus positif lebih merugikan daripada alarm palsu.",
            c=fmt(float(cuts[best])),
            se=fmt(float(sens[best])),
            sp=fmt(float(spec[best])),
        ),
    ]
    if other is not None:
        cases2, controls2 = _groups(other, truth)
        hi2 = bool(np.median(cases2) >= np.median(controls2))
        s2 = 1.0 if hi2 else -1.0
        auc2, w10, w01 = _delong(s2 * cases2, s2 * controls2)
        cov = float(np.cov(v10, w10, ddof=1)[0, 1] / v10.size + np.cov(v01, w01, ddof=1)[0, 1] / v01.size)
        var2 = _auc_var(w10, w01)
        zz = (auc - auc2) / np.sqrt(var + var2 - 2 * cov)
        pz = float(2 * stats.norm.sf(abs(zz)))
        values.update({"auc_other": auc2, "z": float(zz), "p_value": pz})
        lines.append(
            line(
                "The second score has AUC = {a2}. Difference test (DeLong): z = {z}, {p}: {v_en}.",
                "Skor kedua memiliki AUC = {a2}. Uji beda (DeLong): z = {z}, {p}: {v_id}.",
                a2=fmt(auc2),
                z=fmt(float(zz)),
                p=p_phrase(pz),
                v_en="the two scores differ" if pz < 0.05 else "no clear difference between the two scores",
                v_id="kedua skor berbeda" if pz < 0.05 else "tidak ada perbedaan jelas antara kedua skor",
            )
        )

    def draw(ax: Any, **_: Any) -> None:
        ax.plot(1 - roc["specificity"], roc["sensitivity"], "-")
        ax.plot([0, 1], [0, 1], "--", color="grey")
        ax.plot(1 - spec[best], sens[best], "o", color="red", label="best cut-off")
        ax.set_xlabel("1 - specificity (false alarm rate)")
        ax.set_ylabel("Sensitivity")
        ax.legend()

    return make_report(
        ("ROC curve and AUC", "Kurva ROC dan AUC"),
        (
            "Shows how well a score separates positive from negative cases at every possible cut-off.",
            "Menunjukkan seberapa baik skor memisahkan kasus positif dari negatif pada setiap batas.",
        ),
        [Section(("Result", "Hasil"), lines)],
        values=values,
        tables={"roc": roc},
        plotter=draw,
    )


def _cp(k: int, n: int, level: float) -> tuple[float, float]:
    a = 1 - level
    lo = 0.0 if k == 0 else float(stats.beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


def diagnostic_test(
    tp: int | None = None,
    fp: int | None = None,
    fn: int | None = None,
    tn: int | None = None,
    *,
    predicted: Any = None,
    actual: Any = None,
    prevalence: float | None = None,
    level: float = 0.95,
) -> FieldReport:
    """Accuracy of a yes/no test: sensitivity, specificity, predictive values and likelihood ratios.

    Give the four counts (true positives, false positives, false negatives, true
    negatives), or ``predicted`` and ``actual`` yes/no columns.

    Parameters
    ----------
    prevalence : float, optional
        How common the condition is where the test will be used. Predictive values
        depend strongly on it; by default the share in your data is used.
    level : float, default 0.95
        Coverage of the exact (Clopper-Pearson) intervals, as R's ``binom.test``.
    """
    level = probability(level, "level")
    if predicted is not None or actual is not None:
        p = np.asarray(predicted).astype(bool).ravel()
        a = np.asarray(actual).astype(bool).ravel()
        if p.size != a.size:
            same_length(predicted=np.zeros(p.size), actual=np.zeros(a.size))
        tp, fp, fn, tn = int(np.sum(p & a)), int(np.sum(p & ~a)), int(np.sum(~p & a)), int(np.sum(~p & ~a))
    counts = [tp, fp, fn, tn]
    if any(c is None for c in counts) or any(int(c) < 0 for c in counts if c is not None):
        raise problem(
            "Give tp, fp, fn and tn (counts of 0 or more), or predicted= and actual=.",
            "Berikan tp, fp, fn, dan tn (hitungan 0 atau lebih), atau predicted= dan actual=.",
        )
    tp_, fp_, fn_, tn_ = (int(c) for c in counts if c is not None)
    if tp_ + fn_ == 0 or fp_ + tn_ == 0:
        raise problem(
            "The table needs both positive and negative cases.", "Tabel memerlukan kasus positif dan negatif."
        )
    rows = []

    def add(name: str, k: int, n: int) -> float:
        est = k / n if n else float("nan")
        lo, hi = _cp(k, n, level) if n else (float("nan"), float("nan"))
        rows.append({"measure": name, "estimate": est, "lower": lo, "upper": hi, "k": k, "n": n})
        return est

    sens = add("sensitivity", tp_, tp_ + fn_)
    spec = add("specificity", tn_, tn_ + fp_)
    acc = add("accuracy", tp_ + tn_, tp_ + fp_ + fn_ + tn_)
    prev = (
        (tp_ + fn_) / (tp_ + fp_ + fn_ + tn_) if prevalence is None else probability(prevalence, "prevalence")
    )
    if prevalence is None:
        ppv = add("positive predictive value", tp_, tp_ + fp_)
        npv = add("negative predictive value", tn_, tn_ + fn_)
    else:
        ppv = sens * prev / (sens * prev + (1 - spec) * (1 - prev))
        npv = spec * (1 - prev) / (spec * (1 - prev) + (1 - sens) * prev)
        rows += [
            {
                "measure": "positive predictive value",
                "estimate": ppv,
                "lower": np.nan,
                "upper": np.nan,
                "k": np.nan,
                "n": np.nan,
            },
            {
                "measure": "negative predictive value",
                "estimate": npv,
                "lower": np.nan,
                "upper": np.nan,
                "k": np.nan,
                "n": np.nan,
            },
        ]
    lr_pos = sens / (1 - spec) if spec < 1 else float("inf")
    lr_neg = (1 - sens) / spec if spec > 0 else float("inf")
    tab = pd.DataFrame(rows)
    lines = [
        line(
            "Sensitivity {se}: the test catches {sep}% of real positives. Specificity {sp}: it clears {spp}% of real negatives.",
            "Sensitivitas {se}: tes menangkap {sep}% kasus positif sebenarnya. Spesifisitas {sp}: tes membebaskan {spp}% kasus negatif sebenarnya.",
            se=fmt(sens),
            sep=fmt(100 * sens, 0),
            sp=fmt(spec),
            spp=fmt(100 * spec, 0),
        ),
        line(
            "With the condition in {pv}% of people, a positive result is right {ppv}% of the time and a negative result {npv}% of the time.",
            "Dengan kondisi pada {pv}% orang, hasil positif benar {ppv}% dan hasil negatif benar {npv}%.",
            pv=fmt(100 * prev, 1),
            ppv=fmt(100 * ppv, 0),
            npv=fmt(100 * npv, 0),
        ),
        line(
            "Likelihood ratios: LR+ = {lp} (above 10 is strong evidence for), LR- = {ln} (below 0.1 is strong evidence against).",
            "Rasio kemungkinan: LR+ = {lp} (di atas 10 bukti kuat mendukung), LR- = {ln} (di bawah 0,1 bukti kuat menolak).",
            lp=fmt(lr_pos, 2),
            ln=fmt(lr_neg, 2),
        ),
    ]
    return make_report(
        ("Diagnostic test accuracy", "Akurasi tes diagnostik"),
        (
            "Measures how often a yes/no test gets positive and negative cases right.",
            "Mengukur seberapa sering tes ya/tidak benar untuk kasus positif dan negatif.",
        ),
        [Section(("Result", "Hasil"), lines, tab)],
        values={
            "sensitivity": sens,
            "specificity": spec,
            "accuracy": acc,
            "ppv": ppv,
            "npv": npv,
            "lr_positive": lr_pos,
            "lr_negative": lr_neg,
            "prevalence": prev,
        },
        tables={
            "measures": tab,
            "counts": pd.DataFrame(
                {"actual positive": [tp_, fn_], "actual negative": [fp_, tn_]},
                index=["test positive", "test negative"],
            ),
        },
    )


def agreement(rater1: Any, rater2: Any, weights: str | None = None, level: float = 0.95) -> FieldReport:
    """Cohen's kappa: how much two raters (or two methods) agree beyond chance.

    Parameters
    ----------
    rater1, rater2 : array-like
        The category each rater gave each case (text or numbers).
    weights : {None, "linear", "quadratic"}, default None
        For ordered categories (mild < moderate < severe), weighted kappa gives
        partial credit for near misses. Categories are put in sorted order.
    level : float, default 0.95
    """
    from statsmodels.stats.inter_rater import cohens_kappa

    level = probability(level, "level")
    a = pd.Series(np.asarray(rater1, dtype=object).ravel())
    b = pd.Series(np.asarray(rater2, dtype=object).ravel())
    if a.size != b.size:
        same_length(rater1=np.zeros(a.size), rater2=np.zeros(b.size))
    keep = a.notna() & b.notna()
    a, b = a[keep], b[keep]
    if a.size < 2:
        raise problem("Need at least 2 rated cases.", "Perlu paling sedikit 2 kasus yang dinilai.")
    cats = sorted(set(a) | set(b), key=lambda v: (str(type(v)), v))
    table = pd.crosstab(pd.Categorical(a, cats), pd.Categorical(b, cats), dropna=False).to_numpy(float)
    wt = {None: None, "linear": "linear", "quadratic": "quadratic"}.get(weights, "bad")
    if wt == "bad":
        raise problem(
            "weights must be None, 'linear' or 'quadratic'.",
            "weights harus None, 'linear', atau 'quadratic'.",
        )
    res = cohens_kappa(table, wt=wt) if wt else cohens_kappa(table)
    kappa = float(res.kappa)
    se = float(res.std_kappa)
    zc = float(stats.norm.ppf(0.5 + level / 2))
    lo, hi = kappa - zc * se, kappa + zc * se
    p_obs = float(np.trace(table) / table.sum())
    word = (
        ("poor", "buruk")
        if kappa < 0.2
        else (
            ("fair", "cukup")
            if kappa < 0.4
            else (
                ("moderate", "sedang")
                if kappa < 0.6
                else (("substantial", "besar") if kappa < 0.8 else ("almost perfect", "hampir sempurna"))
            )
        )
    )
    lines = [
        line(
            "Kappa = {k} ({pct}% range {lo} to {hi}): {w_en} agreement (Landis & Koch). They agree on {po}% of cases.",
            "Kappa = {k} (rentang {pct}%: {lo} sampai {hi}): kesepakatan {w_id} (Landis & Koch). Mereka sepakat pada {po}% kasus.",
            k=fmt(kappa),
            pct=int(round(100 * level)),
            lo=fmt(lo),
            hi=fmt(hi),
            w_en=word[0],
            w_id=word[1],
            po=fmt(100 * p_obs, 0),
        ),
        line(
            "Kappa removes the agreement expected by chance alone. For measurements on a scale, use a Bland-Altman plot instead (pm.bland_altman).",
            "Kappa menghapus kesepakatan yang diharapkan karena kebetulan. Untuk pengukuran pada skala, pakai plot Bland-Altman (pm.bland_altman).",
        ),
    ]
    return make_report(
        (
            "Cohen's kappa" + (f" ({weights} weights)" if weights else ""),
            "Kappa Cohen" + (f" (bobot {weights})" if weights else ""),
        ),
        (
            "Measures how often two raters give the same category, beyond what chance would give.",
            "Mengukur seberapa sering dua penilai memberi kategori yang sama, melebihi yang diberikan kebetulan.",
        ),
        [
            Section(
                ("Result", "Hasil"),
                lines,
                pd.DataFrame(table, index=[str(c) for c in cats], columns=[str(c) for c in cats]),
            )
        ],
        values={"kappa": kappa, "se": se, "lower": lo, "upper": hi, "observed_agreement": p_obs},
        tables={"table": pd.DataFrame(table, index=[str(c) for c in cats], columns=[str(c) for c in cats])},
    )


def benchmark(
    a: Any, b: Any, paired: bool = False, level: float = 0.95, lower_is_better: bool = True, unit: str = "s"
) -> FieldReport:
    """Compare two systems' run times (or latencies, energy...): ratio of geometric means with a range.

    Parameters
    ----------
    a, b : array-like
        Repeated measurements for system A (baseline) and B (new), above 0.
    paired : bool, default False
        True when row i of a and b used the same input (same test case).
    level : float, default 0.95
    lower_is_better : bool, default True
        For run times and latency lower is better; set False for throughput.
    unit : str, default "s"

    Returns
    -------
    FieldReport
        ``.values``: ``ratio`` (B / A on the geometric-mean scale), ``lower``,
        ``upper``, ``p_value``, ``speedup`` (A / B). The range comes from a t-test
        on the logs, as R's ``t.test(log(b), log(a))`` (Welch) or paired.
    """
    level = probability(level, "level")
    x = numbers(a, "a", min_n=2, positive=True, drop_missing=False)
    y = numbers(b, "b", min_n=2, positive=True, drop_missing=False)
    if paired:
        same_length(a=x, b=y)
        d = np.log(y) - np.log(x)
        res = stats.ttest_1samp(d, 0.0)
        diff = float(d.mean())
        se = float(d.std(ddof=1) / np.sqrt(d.size))
        df = d.size - 1
    else:
        lx, ly = np.log(x), np.log(y)
        res = stats.ttest_ind(ly, lx, equal_var=False)
        diff = float(ly.mean() - lx.mean())
        vx, vy = lx.var(ddof=1) / lx.size, ly.var(ddof=1) / ly.size
        se = float(np.sqrt(vx + vy))
        df = float((vx + vy) ** 2 / (vx**2 / (lx.size - 1) + vy**2 / (ly.size - 1)))
    tcrit = float(stats.t.ppf(0.5 + level / 2, df))
    ratio, lo, hi = float(np.exp(diff)), float(np.exp(diff - tcrit * se)), float(np.exp(diff + tcrit * se))
    p = float(res.pvalue)
    better = (ratio < 1) == lower_is_better
    clear = p < 1 - level
    pct = abs(ratio - 1) * 100
    lines = [
        line(
            "B / A = {r} (range {lo} to {hi}): B is {pct}% {dir_en} than A on average ({p}).",
            "B / A = {r} (rentang {lo} sampai {hi}): B rata-rata {pct}% {dir_id} daripada A ({p}).",
            r=fmt(ratio),
            lo=fmt(lo),
            hi=fmt(hi),
            pct=fmt(pct, 1),
            dir_en="lower" if ratio < 1 else "higher",
            dir_id="lebih rendah" if ratio < 1 else "lebih tinggi",
            p=p_phrase(p),
        ),
        line(
            "{verdict_en}",
            "{verdict_id}",
            verdict_en=("B is clearly better." if better else "B is clearly worse.")
            if clear
            else "The difference could be noise: run more repetitions or remove outside load.",
            verdict_id=("B jelas lebih baik." if better else "B jelas lebih buruk.")
            if clear
            else "Perbedaannya bisa jadi derau: jalankan lebih banyak ulangan atau hilangkan beban luar.",
        ),
        line(
            "Geometric means: A = {ga} {u}, B = {gb} {u}. Ratios of run times are compared on a log scale because timings are skewed.",
            "Rata-rata geometrik: A = {ga} {u}, B = {gb} {u}. Rasio waktu dibandingkan pada skala log karena waktu menceng.",
            ga=fmt(float(np.exp(np.log(x).mean()))),
            gb=fmt(float(np.exp(np.log(y).mean()))),
            u=unit,
        ),
    ]
    return make_report(
        ("Benchmark comparison", "Perbandingan benchmark"),
        (
            "Compares two systems' measurements as a ratio, with a range that shows how sure the comparison is.",
            "Membandingkan pengukuran dua sistem sebagai rasio, dengan rentang yang menunjukkan kepastian perbandingan.",
        ),
        [Section(("Result", "Hasil"), lines)],
        values={
            "ratio": ratio,
            "lower": lo,
            "upper": hi,
            "p_value": p,
            "speedup": 1 / ratio,
            "df": float(df),
        },
    )
