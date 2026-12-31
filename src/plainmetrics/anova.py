"""ANOVA family: one-way (classic, Welch, Brown-Forsythe), factorial, ANCOVA,
repeated measures and mixed designs, and MANOVA, with their assumption checks.

Numbers match R: ``oneway.test``, ``car::Anova`` (with ``contr.sum``),
``afex::aov_ez``, ``summary.manova`` and ``car::Manova``, ``car::leveneTest``,
``bartlett.test`` and ``mauchly.test``. See the tests for each reference.
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from . import _effects as fx
from . import _linmodel as lm
from ._compat import check_alpha
from ._groupdata import check_conf, describe, samples_from
from ._hints import did_you_mean
from ._result import Report, Result
from ._twolang import EffectSize, M, TestResult, make, num, pp, size_word

# ---------------------------------------------------------------------------------------------
# One-way ANOVA
# ---------------------------------------------------------------------------------------------

_METHODS = {
    "classic": ("One-way ANOVA", "ANOVA satu arah"),
    "welch": ("Welch's ANOVA", "ANOVA Welch"),
    "brown-forsythe": ("Brown-Forsythe ANOVA", "ANOVA Brown-Forsythe"),
}


def _oneway_numbers(samples: list[np.ndarray]) -> dict:
    k = len(samples)
    n = np.array([s.size for s in samples], dtype=float)
    means = np.array([s.mean() for s in samples])
    var = np.array([s.var(ddof=1) for s in samples])
    N = n.sum()
    grand = np.concatenate(samples).mean()
    ssb = float((n * (means - grand) ** 2).sum())
    ssw = float(((n - 1) * var).sum())
    df1, df2 = k - 1, N - k
    msw = ssw / df2
    return {
        "k": k,
        "n": n,
        "means": means,
        "var": var,
        "N": N,
        "ssb": ssb,
        "ssw": ssw,
        "df1": df1,
        "df2": df2,
        "msw": msw,
    }


def _welch(o: dict) -> tuple[float, float, float]:
    """Welch (1951) F, as R's ``oneway.test(var.equal = FALSE)``."""
    k, n, m, v = o["k"], o["n"], o["means"], o["var"]
    w = n / v
    mw = (w * m).sum() / w.sum()
    tmp = ((1 - w / w.sum()) ** 2 / (n - 1)).sum() / (k**2 - 1)
    f = ((w * (m - mw) ** 2).sum() / (k - 1)) / (1 + 2 * (k - 2) * tmp)
    df2 = 1 / (3 * tmp)
    return float(f), float(k - 1), float(df2)


def _brown_forsythe(o: dict) -> tuple[float, float, float]:
    """Brown-Forsythe (1974) F* for means, with Satterthwaite's df."""
    n, v, N = o["n"], o["var"], o["N"]
    c = (1 - n / N) * v
    f = o["ssb"] / c.sum()
    df2 = c.sum() ** 2 / ((c**2) / (n - 1)).sum()
    return float(f), float(o["k"] - 1), float(df2)


def anova_oneway(
    *groups,
    data=None,
    y: str | None = None,
    group: str | None = None,
    method: str = "classic",
    alpha: float = 0.05,
    conf_level: float = 0.95,
) -> TestResult:
    """One-way ANOVA: do the averages of three or more separate groups differ?

    Parameters
    ----------
    *groups : array-likes or a dict of groups
        Or ``data=`` with ``y=`` (the outcome) and ``group=`` columns.
    method : {"classic", "welch", "brown-forsythe"}, default "classic"
        "classic" assumes the groups have the same spread. "welch" does not,
        and is the safer choice when spreads or group sizes differ (Delacre
        and others, 2019). "brown-forsythe" is the Brown-Forsythe F* test.
    alpha, conf_level : float

    Returns
    -------
    TestResult
        Effect sizes: eta squared (with CI), omega squared, epsilon squared
        and Cohen's f. ``table`` gives n, mean, SD, median and IQR per group.
        ``details["anova_table"]`` holds the classic ANOVA table.

    Notes
    -----
    Matches R ``oneway.test(var.equal = TRUE/FALSE)`` and
    ``effectsize::eta_squared``. Follow a clear result with
    :func:`plainmetrics.posthoc` to see which groups differ. The rank-based
    alternative is :func:`plainmetrics.kruskal_wallis`.
    """
    alpha, conf = check_alpha(alpha), check_conf(conf_level)
    if method not in _METHODS:
        raise ValueError(f"method must be one of {tuple(_METHODS)}; got {method!r}.")
    names, samples = samples_from(groups, data, y, group, minimum=2)
    if len(samples) < 2:
        raise ValueError("ANOVA needs at least 2 groups.")
    o = _oneway_numbers(samples)
    if o["ssw"] == 0:
        raise ValueError("Every value is the same within each group, so the ANOVA cannot be run.")
    f_classic = (o["ssb"] / o["df1"]) / o["msw"]
    if method == "classic":
        f, df1, df2 = f_classic, float(o["df1"]), float(o["df2"])
    elif method == "welch":
        if np.any(o["var"] == 0):
            raise ValueError(
                "Welch's ANOVA needs some spread in every group; one group has identical values."
            )
        f, df1, df2 = _welch(o)
    else:
        f, df1, df2 = _brown_forsythe(o)
    p = float(stats.f.sf(f, df1, df2))
    sig = bool(p < alpha)
    sst = o["ssb"] + o["ssw"]
    eta = fx.partial_eta_squared(
        f_classic, o["df1"], o["df2"], conf, name="eta squared", name_id="eta kuadrat"
    )
    omega = (o["ssb"] - o["df1"] * o["msw"]) / (sst + o["msw"])
    eps = (o["ssb"] - o["df1"] * o["msw"]) / sst
    cohen_f = math.sqrt(eta.value / (1 - eta.value)) if eta.value < 1 else float("inf")
    effects = [
        EffectSize(
            "omega squared", omega, None, conf, size_word(omega, fx.ETA_CUTS), name_id="omega kuadrat"
        ),
        EffectSize(
            "epsilon squared", eps, None, conf, size_word(eps, fx.ETA_CUTS), name_id="epsilon kuadrat"
        ),
        EffectSize("Cohen's f", cohen_f, None, conf, size_word(cohen_f, fx.F_CUTS), name_id="f Cohen"),
    ]
    k = o["k"]
    nums = M(
        "F({d1}, {d2}) = {f}, {p}",
        "F({d1}, {d2}) = {f}, {p}",
        d1=int(df1),
        d2=int(df2) if method == "classic" else num(df2, 2),
        f=num(f),
        p=pp(p),
    )
    desc = describe(names, samples)
    hi = desc.loc[desc["mean"].idxmax(), "group"]
    lo = desc.loc[desc["mean"].idxmin(), "group"]
    if sig:
        verdict = M(
            "The {k} group averages are not all the same ({nums}). Highest: {hi}; lowest: {lo}.",
            "Rata-rata {k} kelompok tidak semuanya sama ({nums}). Tertinggi: {hi}; terendah: {lo}.",
            k=k,
            nums=nums,
            hi=hi,
            lo=lo,
        )
        meaning = M(
            "At least one group's average differs from the others. ANOVA does not say which ones; "
            "eta squared ({e}) says the group explains about {pct}% of the spread in the outcome.",
            "Setidaknya satu rata-rata kelompok berbeda dari yang lain. ANOVA tidak menyebut kelompok mana; "
            "eta kuadrat ({e}) berarti kelompok menjelaskan sekitar {pct}% keragaman variabel hasil.",
            e=num(eta.value),
            pct=num(100 * eta.value, 1),
        )
        rec = "tukey" if method == "classic" else "games-howell"
        next_step = M(
            "Run a post-hoc test to see which pairs differ, for example pm.posthoc(df, y=..., group=..., "
            "method='{rec}'). pm.which_posthoc() helps you choose. Check the assumptions with "
            "pm.group_assumptions(); if spreads differ, use method='welch'.",
            "Jalankan uji post-hoc untuk melihat pasangan mana yang berbeda, misalnya pm.posthoc(df, y=..., "
            "group=..., method='{rec}'). pm.which_posthoc() membantu memilih. Periksa asumsi dengan "
            "pm.group_assumptions(); jika sebaran berbeda, pakai method='welch'.",
            rec=rec,
        )
    else:
        verdict = M(
            "No clear difference among the {k} group averages ({nums}).",
            "Tidak ada perbedaan jelas di antara rata-rata {k} kelompok ({nums}).",
            k=k,
            nums=nums,
        )
        meaning = M(
            "The averages differ by no more than chance would easily give. That is not proof they are equal; "
            "a small study can miss a real difference.",
            "Rata-rata berbeda tidak lebih dari yang mudah muncul karena kebetulan. Itu bukan bukti bahwa "
            "semuanya sama; studi kecil bisa melewatkan perbedaan nyata.",
        )
        next_step = M(
            "Report the group averages and eta squared with its interval. Do not run post-hoc tests to hunt "
            "for a difference. pm.power_anova(f=..., groups=k, power=0.8) shows the sample a real difference would need.",
            "Laporkan rata-rata kelompok dan eta kuadrat beserta selangnya. Jangan menjalankan uji post-hoc "
            "untuk mencari-cari perbedaan. pm.power_anova(f=..., groups=k, power=0.8) menunjukkan ukuran sampel yang "
            "diperlukan.",
        )
    table = pd.DataFrame(
        {
            "source": ["between groups", "within groups", "total"],
            "SS": [o["ssb"], o["ssw"], sst],
            "df": [o["df1"], o["df2"], o["N"] - 1],
            "MS": [o["ssb"] / o["df1"], o["msw"], np.nan],
            "F": [f_classic, np.nan, np.nan],
        }
    )
    en, id_ = _METHODS[method]
    return make(
        test=en,
        test_id=id_,
        key="anova_oneway",
        statistic=f,
        p_value=p,
        alpha=alpha,
        significant=sig,
        statistic_name="F",
        checks=M(
            "Whether the averages of {k} separate groups differ."
            + (" This version does not assume equal spreads." if method != "classic" else ""),
            "Apakah rata-rata {k} kelompok yang terpisah berbeda."
            + (" Versi ini tidak mengasumsikan sebaran yang sama." if method != "classic" else ""),
            k=k,
        ),
        null=M(
            "all groups have the same true average", "semua kelompok memiliki rata-rata sebenarnya yang sama"
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        effect=eta,
        effects=effects,
        table=desc,
        details={
            "df1": df1,
            "df2": df2,
            "method": method,
            "groups": names,
            "anova_table": table,
            "f_classic": f_classic,
        },
    )


# ---------------------------------------------------------------------------------------------
# Factorial ANOVA and ANCOVA
# ---------------------------------------------------------------------------------------------


def _partial_omega(f: float, df1: float, n_total: float) -> float:
    """Partial omega squared from F, as ``effectsize::omega_squared(partial = TRUE)``."""
    return (f - 1) * df1 / (f * df1 + n_total - df1)


def _term_result(term, ss, df1, sse, df2, alpha, conf, outcome, n_total) -> TestResult:
    f = (ss / df1) / (sse / df2)
    p = float(stats.f.sf(f, df1, df2))
    sig = bool(p < alpha)
    eta = fx.partial_eta_squared(f, df1, df2, conf)
    om = _partial_omega(f, df1, n_total)
    is_inter = ":" in term
    nice = term.replace(":", " x ")
    nums = M(
        "F({d1}, {d2}) = {f}, {p}", "F({d1}, {d2}) = {f}, {p}", d1=int(df1), d2=int(df2), f=num(f), p=pp(p)
    )
    if is_inter:
        verdict = (
            M(
                "The effect of one factor depends on the other ({t}; {nums}).",
                "Pengaruh satu faktor bergantung pada faktor lain ({t}; {nums}).",
                t=nice,
                nums=nums,
            )
            if sig
            else M(
                "No clear interaction between {t} ({nums}).",
                "Tidak ada interaksi jelas antara {t} ({nums}).",
                t=nice,
                nums=nums,
            )
        )
        meaning = (
            M(
                "Read the main effects with care: they average over a pattern that changes. Plot the cell means "
                "(pm.plot_interaction) and compare simple effects.",
                "Baca efek utama dengan hati-hati: efek itu merata-ratakan pola yang berubah. Gambarkan rata-rata "
                "sel (pm.plot_interaction) dan bandingkan efek sederhana.",
            )
            if sig
            else M(
                "Each factor's effect looks similar at every level of the other, so the main effects can be "
                "read on their own.",
                "Pengaruh tiap faktor tampak serupa di setiap level faktor lain, jadi efek utama dapat dibaca "
                "sendiri-sendiri.",
            )
        )
    else:
        verdict = (
            M(
                "{t} makes a clear difference to {y} ({nums}).",
                "{t} membuat perbedaan jelas pada {y} ({nums}).",
                t=nice,
                y=outcome,
                nums=nums,
            )
            if sig
            else M(
                "No clear effect of {t} on {y} ({nums}).",
                "Tidak ada efek jelas {t} terhadap {y} ({nums}).",
                t=nice,
                y=outcome,
                nums=nums,
            )
        )
        meaning = M(
            "Partial eta squared is {e}: {t} accounts for that share of the spread left after the other terms.",
            "Eta kuadrat parsial {e}: {t} menjelaskan porsi keragaman sebesar itu setelah suku lain.",
            e=num(eta.value),
            t=nice,
        )
    next_step = (
        M(
            "For a factor with 3 or more levels, see which levels differ with pm.posthoc() or compare "
            "estimated marginal means. Report F, df, p and partial eta squared.",
            "Untuk faktor dengan 3 level atau lebih, lihat level mana yang berbeda dengan pm.posthoc() atau "
            "bandingkan rata-rata marginal. Laporkan F, df, p dan eta kuadrat parsial.",
        )
        if sig
        else M(
            "Report F, df, p and partial eta squared with its interval.",
            "Laporkan F, df, p dan eta kuadrat parsial beserta selangnya.",
        )
    )
    return make(
        test=f"ANOVA effect: {nice}",
        test_id=f"Efek ANOVA: {nice}",
        key="anova_term",
        statistic=f,
        p_value=p,
        alpha=alpha,
        significant=sig,
        statistic_name="F",
        checks=M(
            "Whether {t} changes the average of {y}, holding the other terms fixed.",
            "Apakah {t} mengubah rata-rata {y}, dengan suku lain dibuat tetap.",
            t=nice,
            y=outcome,
        ),
        null=M("{t} has no effect on the average", "{t} tidak berpengaruh pada rata-rata", t=nice),
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        effect=eta,
        effects=[
            EffectSize(
                "partial omega squared",
                om,
                None,
                conf,
                size_word(om, fx.ETA_CUTS),
                name_id="omega kuadrat parsial",
            )
        ],
        details={"term": term, "SS": ss, "df1": df1, "df2": df2, "n": n_total},
    )


def _check_cols(df, cols):
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Pass the data as a pandas DataFrame with one row per observation.")
    for c in cols:
        if c not in df.columns:
            raise KeyError(
                f"Column {c!r} is not in the data.{did_you_mean(c, df.columns)} Columns: {list(df.columns)}."
            )


def _as_list(x) -> list[str]:
    if x is None:
        return []
    return [x] if isinstance(x, str) else list(x)


def anova(
    data: pd.DataFrame,
    y: str,
    between,
    *,
    covariates=None,
    typ: int = 3,
    alpha: float = 0.05,
    conf_level: float = 0.95,
) -> Report:
    """Factorial ANOVA (two or more factors, with all their interactions), or ANCOVA with covariates.

    Parameters
    ----------
    data : DataFrame, one row per observation
    y : str
        The outcome column.
    between : str or list of str
        The factor columns. All interactions among them are included.
    covariates : str or list of str, optional
        Numeric columns to adjust for (ANCOVA).
    typ : {1, 2, 3}, default 3
        Type of sums of squares. Type III (the SPSS default) tests each term
        after all others, using sum-to-zero coding. Type II respects
        marginality (R's ``car::Anova`` default). Type I is sequential (R's
        ``aov``). They agree when every cell has the same size.

    Returns
    -------
    Report
        One :class:`TestResult` per term, plus ``details`` with the ANOVA
        table (``report.table``).

    Notes
    -----
    Matches ``car::Anova(lm(y ~ A * B, contrasts = list(A = contr.sum, ...)), type = 3)``.
    """
    alpha, conf = check_alpha(alpha), check_conf(conf_level)
    factors, covs = _as_list(between), _as_list(covariates)
    if not factors:
        raise ValueError("Name at least one factor in between=.")
    _check_cols(data, [y, *factors, *covs])
    df = data[[y, *factors, *covs]].dropna().copy()
    for f in factors:
        df[f] = df[f].astype("category").cat.remove_unused_categories()
    yv = pd.to_numeric(df[y], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(yv).all():
        raise TypeError(f"The outcome {y!r} must be numbers.")
    terms, _levels = lm.build_terms(df, factors, covs)
    H, E, df_err = lm.hypothesis_sscp(terms, yv, typ)
    sse = float(E[0, 0])
    if df_err <= 0 or sse <= 0:
        raise ValueError(
            "Not enough observations to estimate the error: each cell needs more than one value."
        )
    results: list[Result] = []
    rows = []
    for t in terms:
        ss = float(H[t.name][0, 0])
        d1 = lm.term_df(t)
        res = _term_result(t.name, ss, d1, sse, df_err, alpha, conf, y, len(df))
        results.append(res)
        rows.append(
            {
                "term": t.name,
                "SS": ss,
                "df": d1,
                "MS": ss / d1,
                "F": res.statistic,
                "p": res.p_value,
                "partial_eta_sq": res.effect.value if res.effect is not None else np.nan,
            }
        )
    rows.append(
        {
            "term": "Residuals",
            "SS": sse,
            "df": df_err,
            "MS": sse / df_err,
            "F": np.nan,
            "p": np.nan,
            "partial_eta_sq": np.nan,
        }
    )
    kind = "ANCOVA" if covs else ("Factorial ANOVA" if len(factors) > 1 else "ANOVA")
    rep = Report(title=f"{kind} (Type {typ} sums of squares)", results=results)
    rep.table = pd.DataFrame(rows)  # type: ignore[attr-defined]
    return rep


def ancova(
    data: pd.DataFrame,
    y: str,
    group: str,
    covariates,
    *,
    typ: int = 3,
    alpha: float = 0.05,
    conf_level: float = 0.95,
) -> Report:
    """ANCOVA: compare group averages after adjusting for one or more covariates.

    Adds two things to :func:`anova` with covariates: a check that the
    covariate's slope is the same in every group (homogeneity of regression
    slopes, an assumption of ANCOVA), and the adjusted means of each group
    at the covariates' averages (``report.adjusted_means``).

    Notes
    -----
    Matches ``car::Anova(..., type = 3)`` and ``emmeans::emmeans(fit, "group")``.
    """
    covs = _as_list(covariates)
    if not covs:
        raise ValueError("ANCOVA needs at least one covariate; without one, use pm.anova_oneway().")
    rep = anova(data, y, group, covariates=covs, typ=typ, alpha=alpha, conf_level=conf_level)
    df = data[[y, group, *covs]].dropna().copy()
    df[group] = df[group].astype("category").cat.remove_unused_categories()
    yv = df[y].to_numpy(dtype=float)
    # Homogeneity of slopes: add group x covariate products and test them together.
    base_terms, _ = lm.build_terms(df, [group], covs)
    g_cols = base_terms[0].columns
    extra = []
    for t in base_terms[1:]:
        cols = np.einsum("ni,nj->nij", g_cols, t.columns).reshape(len(df), -1)
        extra.append(lm.Term(f"{group}:{t.name}", (group, t.name), cols))
    n = len(df)
    X0 = lm.design(base_terms, n)
    X1 = lm.design(base_terms + extra, n)
    rss0, rss1 = float(lm.rss(X0, yv)[0, 0]), float(lm.rss(X1, yv)[0, 0])
    d1 = lm.rank(X1) - lm.rank(X0)
    d2 = n - lm.rank(X1)
    f = ((rss0 - rss1) / d1) / (rss1 / d2)
    p = float(stats.f.sf(f, d1, d2))
    a = check_alpha(alpha)
    bad = bool(p < a)
    nums = M("F({d1}, {d2}) = {f}, {p}", "F({d1}, {d2}) = {f}, {p}", d1=d1, d2=d2, f=num(f), p=pp(p))
    slopes = make(
        test="Homogeneity of regression slopes (ANCOVA assumption)",
        test_id="Homogenitas kemiringan regresi (asumsi ANCOVA)",
        key="ancova_slopes",
        statistic=f,
        p_value=p,
        alpha=a,
        significant=bad,
        statistic_name="F",
        kind="assumption",
        checks=M(
            "Whether the covariate's link with {y} has the same slope in every group.",
            "Apakah hubungan kovariat dengan {y} memiliki kemiringan yang sama di setiap kelompok.",
            y=y,
        ),
        null=M("the slopes are the same in every group", "kemiringannya sama di setiap kelompok"),
        verdict=(
            M(
                "The slopes differ between groups ({nums}).",
                "Kemiringan berbeda antar kelompok ({nums}).",
                nums=nums,
            )
            if bad
            else M(
                "No clear sign that the slopes differ ({nums}).",
                "Tidak ada tanda jelas bahwa kemiringan berbeda ({nums}).",
                nums=nums,
            )
        ),
        meaning=(
            M(
                "The group difference depends on the covariate's value, so one adjusted difference does not "
                "describe the data.",
                "Perbedaan kelompok bergantung pada nilai kovariat, sehingga satu selisih yang disesuaikan tidak "
                "menggambarkan data.",
            )
            if bad
            else M(
                "The ANCOVA assumption of parallel slopes looks fine.",
                "Asumsi ANCOVA tentang kemiringan sejajar tampak terpenuhi.",
            )
        ),
        next_step=(
            M(
                "Report the interaction model instead, or compare groups at chosen covariate values "
                "(Johnson-Neyman).",
                "Laporkan model interaksi, atau bandingkan kelompok pada nilai kovariat tertentu "
                "(Johnson-Neyman).",
            )
            if bad
            else M("No change needed for this assumption.", "Tidak perlu perubahan untuk asumsi ini.")
        ),
    )
    rep.results.append(slopes)
    # Adjusted means at the covariate averages.
    X = lm.design(base_terms, n)
    beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
    levels = list(df[group].cat.categories)
    k = len(levels)
    rows = []
    for j, level in enumerate(levels):
        g_row = np.zeros(k - 1)
        if j < k - 1:
            g_row[j] = 1.0
        else:
            g_row[:] = -1.0
        x0 = np.concatenate([[1.0], g_row, np.zeros(len(covs))])
        rows.append(
            {
                "group": str(level),
                "adjusted_mean": float(x0 @ beta),
                "raw_mean": float(yv[df[group].to_numpy() == level].mean()),
            }
        )
    resid = yv - X @ beta
    s2 = float(resid @ resid) / (n - lm.rank(X))
    cov = s2 * np.linalg.pinv(X.T @ X)
    for j, row in enumerate(rows):
        g_row = np.zeros(k - 1)
        if j < k - 1:
            g_row[j] = 1.0
        else:
            g_row[:] = -1.0
        x0 = np.concatenate([[1.0], g_row, np.zeros(len(covs))])
        row["se"] = float(math.sqrt(x0 @ cov @ x0))
    rep.adjusted_means = pd.DataFrame(rows)  # type: ignore[attr-defined]
    rep.title = f"ANCOVA (Type {typ} sums of squares)"
    return rep


# ---------------------------------------------------------------------------------------------
# Repeated measures and mixed ANOVA
# ---------------------------------------------------------------------------------------------


def _lin_hyp(X: np.ndarray, Y: np.ndarray, cols: list[int]) -> np.ndarray:
    """Hypothesis SSCP for setting the coefficients in ``cols`` to zero (Type III)."""
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ X.T @ Y
    L = np.zeros((len(cols), X.shape[1]))
    for i, c in enumerate(cols):
        L[i, c] = 1.0
    lb = L @ beta
    mid = np.linalg.pinv(L @ xtx_inv @ L.T)
    return lb.T @ mid @ lb


def mauchly_numbers(E: np.ndarray, v: int, cells: int | None = None) -> tuple[float, float, float]:
    """Mauchly's W, chi-square and p-value, as R's ``mauchly.test`` and ``car::Anova``.

    Like R, the small second-order correction uses the number of conditions
    (``cells``) in one place where Anderson's textbook formula uses the number
    of contrasts; the difference only shows from the third decimal of p.
    """
    p = E.shape[0]
    cells = p if cells is None else cells
    psi = E / v
    logw = math.log(np.linalg.det(psi)) - p * math.log(np.trace(psi) / p)
    rho = 1 - (2 * p**2 + p + 2) / (6 * p * v)
    w2 = (p + 2) * (p - 1) * (p - 2) * (2 * p**3 + 6 * p**2 + 3 * cells + 2) / (288 * (v * p * rho) ** 2)
    z = -v * rho * logw
    f = p * (p + 1) / 2 - 1
    pr1 = stats.chi2.sf(z, f)
    pr2 = stats.chi2.sf(z, f + 4)
    return float(math.exp(logw)), float(z), float(pr1 + w2 * (pr2 - pr1))


def gg_epsilon(E: np.ndarray) -> float:
    lam = np.linalg.eigvalsh(E)
    lam = lam[lam > 0]
    p = E.shape[0]
    return float((lam.sum() / p) ** 2 / ((lam**2).sum() / p))


def hf_epsilon(gg: float, v: int, p: int) -> float:
    """Huynh-Feldt epsilon with Lecoutre's correction, as ``car::Anova``."""
    return float(((v + 1) * p * gg - 2) / (p * (v - p * gg)))


def rm_anova(
    data: pd.DataFrame,
    y: str,
    within,
    subject: str,
    *,
    between=None,
    correction: str = "auto",
    alpha: float = 0.05,
    conf_level: float = 0.95,
) -> Report:
    """Repeated-measures ANOVA, or mixed ANOVA when ``between`` factors are given.

    Parameters
    ----------
    data : long DataFrame, one row per subject and condition
    y : str
        The outcome column.
    within : str or list of str
        Factors measured on the same subjects (for example time).
    subject : str
        The column that identifies each subject. Subjects with a missing
        condition are left out (with a note).
    between : str or list of str, optional
        Factors that separate subjects into groups (mixed ANOVA).
    correction : {"auto", "none", "gg", "hf"}, default "auto"
        Sphericity correction of the degrees of freedom. "auto" uses
        Greenhouse-Geisser when Mauchly's test rejects sphericity, as many
        textbooks advise; the table always shows all three p-values.

    Returns
    -------
    Report
        Mauchly's test for each within effect with 3 or more levels, then
        one result per effect with partial and generalized eta squared.
        ``report.table`` has uncorrected, Greenhouse-Geisser and Huynh-Feldt
        p-values.

    Notes
    -----
    Uses the multivariate approach with orthonormal contrasts and Type III
    tests, which matches ``afex::aov_ez(..., type = 3)`` and ``car::Anova``.
    Rank-based alternative for one within factor: :func:`plainmetrics.friedman`.
    """
    alpha, conf = check_alpha(alpha), check_conf(conf_level)
    if correction not in ("auto", "none", "gg", "hf"):
        raise ValueError("correction must be 'auto', 'none', 'gg' or 'hf'.")
    wf, bf = _as_list(within), _as_list(between)
    if not wf:
        raise ValueError("Name at least one within-subject factor in within=.")
    _check_cols(data, [y, subject, *wf, *bf])
    df = data[[y, subject, *wf, *bf]].dropna().copy()
    if df.duplicated([subject, *wf]).any():
        raise ValueError(
            "Some subjects have more than one value in the same condition. Average them first, for example "
            f"df.groupby([{subject!r}, ...], as_index=False)[{y!r}].mean()."
        )
    w_levels = {}
    for f in wf:
        df[f] = df[f].astype("category").cat.remove_unused_categories()
        w_levels[f] = list(df[f].cat.categories)
        if len(w_levels[f]) < 2:
            raise ValueError(f"Within factor {f!r} needs at least 2 levels.")
    wide = df.pivot_table(index=subject, columns=wf, values=y, aggfunc="first", observed=True)
    full_cols = pd.MultiIndex.from_product([w_levels[f] for f in wf]) if len(wf) > 1 else w_levels[wf[0]]
    wide = wide.reindex(columns=full_cols)
    n_all = len(wide)
    wide = wide.dropna()
    notes = []
    if len(wide) < n_all:
        notes.append(f"{n_all - len(wide)} subject(s) with a missing condition were left out.")
    subj_info = df.drop_duplicates(subject).set_index(subject).loc[wide.index]
    for f in bf:
        if df.groupby(subject)[f].nunique().max() > 1:
            raise ValueError(
                f"Between factor {f!r} changes within a subject; it should be fixed per subject."
            )
        subj_info[f] = subj_info[f].astype("category").cat.remove_unused_categories()
    Y = wide.to_numpy(dtype=float)
    n = Y.shape[0]
    b_terms, _ = lm.build_terms(subj_info.reset_index(drop=True), bf, [])
    X = lm.design(b_terms, n)
    v = n - lm.rank(X)
    if v < 1:
        raise ValueError("Not enough subjects for this design.")
    # Column indices of each between term in X.
    idx, start = {}, 1
    for t in b_terms:
        idx[t.name] = list(range(start, start + t.columns.shape[1]))
        start += t.columns.shape[1]
    ks = [len(w_levels[f]) for f in wf]
    results: list = []
    rows = []
    strata_sse = []
    effects_raw: list[tuple[Any, ...]] = []
    c = int(np.prod(ks))

    # Between-subjects stratum: subject means scaled so sums of squares are on the cell scale.
    ybar = Y @ (np.ones(c) / math.sqrt(c))
    e_b = float(lm.rss(X, ybar)[0, 0])
    strata_sse.append(e_b)
    for t in b_terms:
        h = float(_lin_hyp(X, ybar, idx[t.name]))
        effects_raw.append((t.name, h, len(idx[t.name]), e_b, None, 1, None))

    mauchly_p: dict[str, float] = {}
    for order in range(1, len(wf) + 1):
        for combo in combinations(range(len(wf)), order):
            mats = [
                lm.helmert(k) if i in combo else (np.ones((k, 1)) / math.sqrt(k)) for i, k in enumerate(ks)
            ]
            C = mats[0]
            for m in mats[1:]:
                C = np.kron(C, m)
            Ys = Y @ C
            p = Ys.shape[1]
            E = lm.rss(X, Ys)
            sse = float(np.trace(E))
            strata_sse.append(sse)
            name = ":".join(wf[i] for i in combo)
            if p >= 2:
                if v <= p:
                    notes.append(f"Too few subjects to test sphericity for {name}.")
                else:
                    W, chi, mp = mauchly_numbers(E, v, c)
                    mauchly_p[name] = mp
                    results.append(
                        _mauchly_result(
                            name,
                            W,
                            chi,
                            p * (p + 1) // 2 - 1,
                            mp,
                            gg_epsilon(E),
                            min(1.0, hf_epsilon(gg_epsilon(E), v, p)),
                            alpha,
                        )
                    )
            effects_raw.append((name, float(np.trace(_lin_hyp(X, Ys, [0]))), 1, sse, E, p, name))
            for t in b_terms:
                h = float(np.trace(_lin_hyp(X, Ys, idx[t.name])))
                effects_raw.append((f"{t.name}:{name}", h, len(idx[t.name]), sse, E, p, name))

    total_err = sum(strata_sse)
    for name, ss, q, sse, E, p, wname in effects_raw:
        df1, df2 = q * p, v * p
        f = (ss / df1) / (sse / df2)
        p_unc = float(stats.f.sf(f, df1, df2))
        gg = hf = 1.0
        p_gg = p_hf = p_unc
        if E is not None and p >= 2:
            gg = gg_epsilon(E)
            hf = min(1.0, hf_epsilon(gg, v, p))
            p_gg = float(stats.f.sf(f, df1 * gg, df2 * gg))
            p_hf = float(stats.f.sf(f, df1 * hf, df2 * hf))
        use = correction
        if correction == "auto":
            mp_eff = mauchly_p.get(wname) if wname else None
            use = "gg" if (mp_eff is not None and mp_eff < alpha) else "none"
        if p < 2:
            use = "none"
        p_use = {"none": p_unc, "gg": p_gg, "hf": p_hf}[use]
        eps_use = {"none": 1.0, "gg": gg, "hf": hf}[use]
        ges = ss / (ss + total_err)
        res = _term_result(name, ss, df1, sse, df2, alpha, conf, y, n)
        if use != "none":
            res.p_value = p_use
            res.problem = bool(p_use < alpha)
            note = M(
                " Degrees of freedom corrected by {w} (epsilon = {e}): df {d1} and {d2}, {p}.",
                " Derajat bebas dikoreksi dengan {w} (epsilon = {e}): df {d1} dan {d2}, {p}.",
                w="Greenhouse-Geisser" if use == "gg" else "Huynh-Feldt",
                e=num(eps_use),
                d1=num(df1 * eps_use, 2),
                d2=num(df2 * eps_use, 2),
                p=pp(p_use),
            )
            res.msgs["verdict"] = res.msgs["verdict"] + note
            res.verdict = res.msgs["verdict"].render("en")
        # Partial omega squared from the between-subjects formula does not apply here.
        res.effects = []
        res.effects.append(
            EffectSize(
                "generalized eta squared",
                ges,
                None,
                conf,
                size_word(ges, fx.ETA_CUTS),
                name_id="eta kuadrat tergeneralisasi",
            )
        )
        res.details.update(
            {
                "p_uncorrected": p_unc,
                "p_gg": p_gg,
                "p_hf": p_hf,
                "gg_epsilon": gg,
                "hf_epsilon": hf,
                "correction": use,
                "ges": ges,
            }
        )
        results.append(res)
        rows.append(
            {
                "effect": name,
                "SS": ss,
                "df1": df1,
                "df2": df2,
                "F": f,
                "p": p_unc,
                "GG_eps": gg,
                "p_GG": p_gg,
                "HF_eps": hf,
                "p_HF": p_hf,
                "ges": ges,
            }
        )
    title = "Mixed ANOVA" if bf else "Repeated-measures ANOVA"
    rep = Report(title=title, results=results, notes=notes)
    rep.table = pd.DataFrame(rows)  # type: ignore[attr-defined]
    return rep


def _mauchly_result(effect, W, chi, df, p, gg, hf, alpha) -> TestResult:
    bad = bool(p < alpha)
    nums = M(
        "W = {w}, chi-squared({df}) = {c}, {p}",
        "W = {w}, chi-kuadrat({df}) = {c}, {p}",
        w=num(W),
        df=df,
        c=num(chi),
        p=pp(p),
    )
    return make(
        test=f"Mauchly's test of sphericity ({effect})",
        test_id=f"Uji sferisitas Mauchly ({effect})",
        key="mauchly",
        statistic=W,
        p_value=p,
        alpha=alpha,
        significant=bad,
        statistic_name="W",
        kind="assumption",
        checks=M(
            "Whether the differences between every pair of {e} conditions have the same spread "
            "(sphericity), which repeated-measures ANOVA assumes.",
            "Apakah selisih antara setiap pasangan kondisi {e} memiliki sebaran yang sama (sferisitas), "
            "yang diasumsikan ANOVA pengukuran berulang.",
            e=effect,
        ),
        null=M("sphericity holds", "sferisitas terpenuhi"),
        verdict=(
            M(
                "Sphericity does not hold ({nums}); Greenhouse-Geisser epsilon = {gg}.",
                "Sferisitas tidak terpenuhi ({nums}); epsilon Greenhouse-Geisser = {gg}.",
                nums=nums,
                gg=num(gg),
            )
            if bad
            else M(
                "No clear sign that sphericity fails ({nums}).",
                "Tidak ada tanda jelas bahwa sferisitas gagal ({nums}).",
                nums=nums,
            )
        ),
        meaning=(
            M(
                "The uncorrected F test is too eager to find effects here. The corrected p-values fix this by "
                "shrinking the degrees of freedom.",
                "Uji F tanpa koreksi terlalu mudah menemukan efek di sini. p-value yang dikoreksi memperbaikinya "
                "dengan mengecilkan derajat bebas.",
            )
            if bad
            else M(
                "The uncorrected F test is fine. Mauchly's test has little power in small samples, so many "
                "researchers report the Greenhouse-Geisser p-value anyway.",
                "Uji F tanpa koreksi layak dipakai. Uji Mauchly lemah pada sampel kecil, jadi banyak peneliti "
                "tetap melaporkan p-value Greenhouse-Geisser.",
            )
        ),
        next_step=(
            M(
                "Report the Greenhouse-Geisser corrected result (used automatically). If epsilon is above "
                "0.75, Huynh-Feldt is a little less conservative.",
                "Laporkan hasil terkoreksi Greenhouse-Geisser (dipakai otomatis). Jika epsilon di atas 0,75, "
                "Huynh-Feldt sedikit kurang konservatif.",
            )
            if bad
            else M("No change needed.", "Tidak perlu perubahan.")
        ),
        details={"effect": effect, "chi_squared": chi, "df": df, "gg_epsilon": gg, "hf_epsilon": hf},
    )


# ---------------------------------------------------------------------------------------------
# MANOVA
# ---------------------------------------------------------------------------------------------


def manova_statistics(eig: np.ndarray, q: int, v: int) -> pd.DataFrame:
    """Pillai, Wilks, Hotelling-Lawley and Roy with their F approximations, as R's ``summary.manova``."""
    p = len(eig)
    rows = []
    # Pillai
    test = float((eig / (1 + eig)).sum())
    s = min(p, q)
    nn = 0.5 * (v - p - 1)
    m = 0.5 * (abs(p - q) - 1)
    t1, t2 = 2 * m + s + 1, 2 * nn + s + 1
    rows.append(("Pillai", test, (t2 / t1 * test) / (s - test), s * t1, s * t2))
    # Wilks (Rao's F)
    test = float(np.prod(1 / (1 + eig)))
    a = v - 0.5 * (p - q + 1)
    b = (p * q - 2) / 4
    c0 = p**2 + q**2 - 5
    c = math.sqrt(((p * q) ** 2 - 4) / c0) if c0 > 0 else 1.0
    rows.append(("Wilks", test, ((test ** (-1 / c) - 1) * (a * c - 2 * b)) / p / q, p * q, a * c - 2 * b))
    # Hotelling-Lawley
    test = float(eig.sum())
    t2h = 2 * (s * nn + 1)
    rows.append(("Hotelling-Lawley", test, (t2h * test) / s / s / t1, s * t1, t2h))
    # Roy (upper bound)
    test = float(eig.max())
    r1 = max(p, q)
    r2 = v - r1 + q
    rows.append(("Roy", test, (r2 * test) / r1, r1, r2))
    out = pd.DataFrame(rows, columns=["statistic", "value", "F", "df1", "df2"])
    out["p"] = stats.f.sf(out["F"], out["df1"], out["df2"])
    return out


def manova(
    data: pd.DataFrame,
    outcomes,
    between,
    *,
    covariates=None,
    typ: int = 3,
    statistic: str = "Pillai",
    alpha: float = 0.05,
) -> Report:
    """MANOVA: do groups differ on several outcomes taken together?

    Parameters
    ----------
    data : DataFrame
    outcomes : list of str
        Two or more numeric outcome columns.
    between : str or list of str
        Factor columns (all interactions included).
    covariates : optional numeric columns (MANCOVA).
    typ : {1, 2, 3}, default 3
    statistic : {"Pillai", "Wilks", "Hotelling-Lawley", "Roy"}, default "Pillai"
        Which statistic gives the verdict. Pillai's trace is the most robust
        when assumptions are shaky (Olson, 1976). The table shows all four.

    Returns
    -------
    Report
        Box's M test, then one result per term with all four statistics in
        its ``table``, partial eta squared (from Pillai: V / s) and a
        follow-up suggestion.

    Notes
    -----
    Type I matches R ``summary(manova(...), test = ...)``; Types II and III
    match ``car::Manova`` with ``contr.sum``.
    """
    alpha = check_alpha(alpha)
    ys, factors, covs = _as_list(outcomes), _as_list(between), _as_list(covariates)
    if len(ys) < 2:
        raise ValueError("MANOVA needs at least 2 outcomes; with one outcome use pm.anova().")
    if statistic not in ("Pillai", "Wilks", "Hotelling-Lawley", "Roy"):
        raise ValueError("statistic must be 'Pillai', 'Wilks', 'Hotelling-Lawley' or 'Roy'.")
    if not factors:
        raise ValueError("Name at least one factor in between=.")
    _check_cols(data, [*ys, *factors, *covs])
    df = data[[*ys, *factors, *covs]].dropna().copy()
    for f in factors:
        df[f] = df[f].astype("category").cat.remove_unused_categories()
    Y = df[ys].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    terms, _ = lm.build_terms(df, factors, covs)
    H, E, v = lm.hypothesis_sscp(terms, Y, typ)
    if np.linalg.matrix_rank(E) < len(ys):
        raise ValueError(
            "The outcomes are perfectly related (or too few rows), so MANOVA cannot be run. "
            "Drop an outcome that is a sum or copy of others."
        )
    results: list = []
    if len(factors) == 1 and not covs:
        results.append(box_m(df, ys, factors[0]))
    e_inv = np.linalg.inv(E)
    for t in terms:
        q = lm.term_df(t)
        eig = np.sort(np.real(np.linalg.eigvals(e_inv @ H[t.name])))[::-1]
        eig = np.clip(eig, 0, None)
        tab = manova_statistics(eig, q, v)
        row = tab.loc[tab["statistic"] == statistic].iloc[0]
        p_val = float(row["p"])
        sig = bool(p_val < alpha)
        pillai = float(tab.loc[0, "value"])
        s = min(len(ys), q)
        peta = pillai / s
        nice = t.name.replace(":", " x ")
        nums = M(
            "{st} = {val}, approx. F({d1}, {d2}) = {f}, {p}",
            "{st} = {val}, F perkiraan({d1}, {d2}) = {f}, {p}",
            st=statistic,
            val=num(row["value"]),
            d1=num(row["df1"], 0),
            d2=num(row["df2"], 2),
            f=num(row["F"]),
            p=pp(p_val),
        )
        results.append(
            make(
                test=f"MANOVA effect: {nice}",
                test_id=f"Efek MANOVA: {nice}",
                key="manova_term",
                statistic=float(row["value"]),
                p_value=p_val,
                alpha=alpha,
                significant=sig,
                statistic_name=statistic,
                checks=M(
                    "Whether {t} changes the outcomes ({ys}) when they are looked at together.",
                    "Apakah {t} mengubah variabel hasil ({ys}) bila dilihat bersama-sama.",
                    t=nice,
                    ys=", ".join(ys),
                ),
                null=M(
                    "{t} has no effect on any combination of the outcomes",
                    "{t} tidak berpengaruh pada kombinasi apa pun dari variabel hasil",
                    t=nice,
                ),
                verdict=(
                    M(
                        "{t} makes a clear difference to the outcomes taken together ({nums}).",
                        "{t} membuat perbedaan jelas pada variabel hasil secara bersama-sama ({nums}).",
                        t=nice,
                        nums=nums,
                    )
                    if sig
                    else M(
                        "No clear effect of {t} on the outcomes taken together ({nums}).",
                        "Tidak ada efek jelas {t} pada variabel hasil secara bersama-sama ({nums}).",
                        t=nice,
                        nums=nums,
                    )
                ),
                meaning=(
                    M(
                        "At least one outcome, or a combination of them, differs. The four statistics usually "
                        "agree; when they do not, trust Pillai's trace.",
                        "Setidaknya satu variabel hasil, atau kombinasinya, berbeda. Keempat statistik biasanya "
                        "sejalan; jika tidak, percayai Pillai's trace.",
                    )
                    if sig
                    else M(
                        "The groups look alike on the outcomes together.",
                        "Kelompok tampak serupa pada variabel hasil secara bersama-sama.",
                    )
                ),
                next_step=(
                    M(
                        "Follow up with a univariate ANOVA for each outcome (pm.anova) and adjust for several "
                        "tests, or with discriminant analysis to see which combination separates the groups.",
                        "Lanjutkan dengan ANOVA univariat untuk tiap variabel hasil (pm.anova) dan sesuaikan "
                        "untuk banyak uji, atau analisis diskriminan untuk melihat kombinasi yang memisahkan "
                        "kelompok.",
                    )
                    if sig
                    else M(
                        "Report Pillai's trace with F, df and p.",
                        "Laporkan Pillai's trace beserta F, df dan p.",
                    )
                ),
                effect=EffectSize(
                    "partial eta squared (Pillai)",
                    peta,
                    None,
                    0.95,
                    size_word(peta, fx.ETA_CUTS),
                    name_id="eta kuadrat parsial (Pillai)",
                ),
                table=tab,
                details={"term": t.name, "eigenvalues": eig.tolist(), "df_error": v},
            )
        )
    return Report(title=f"MANOVA (Type {typ})", results=results)


def box_m(data: pd.DataFrame, outcomes, group: str, alpha: float = 0.001) -> TestResult:
    """Box's M test: do the groups have the same covariance matrix (a MANOVA assumption)?

    The usual cut-off is 0.001, because Box's M is very sensitive in large
    samples and to non-normal data (Tabachnick and Fidell, 2019).
    Matches ``biotools::boxM`` (chi-square approximation).
    """
    alpha = check_alpha(alpha)
    ys = _as_list(outcomes)
    _check_cols(data, [*ys, group])
    df = data[[*ys, group]].dropna()
    p = len(ys)
    groups = [g[ys].to_numpy(dtype=float) for _, g in df.groupby(group, observed=True)]
    g = len(groups)
    ns = np.array([x.shape[0] for x in groups])
    if np.any(ns <= p):
        raise ValueError("Box's M needs more rows than outcomes in every group.")
    N = ns.sum()
    covs = [np.cov(x, rowvar=False) for x in groups]
    sp = sum((n - 1) * c for n, c in zip(ns, covs, strict=True)) / (N - g)
    m_stat = (N - g) * math.log(np.linalg.det(sp)) - sum(
        (n - 1) * math.log(np.linalg.det(c)) for n, c in zip(ns, covs, strict=True)
    )
    c1 = (2 * p**2 + 3 * p - 1) / (6 * (p + 1) * (g - 1)) * ((1 / (ns - 1)).sum() - 1 / (N - g))
    chi = m_stat * (1 - c1)
    dfc = p * (p + 1) * (g - 1) / 2
    pv = float(stats.chi2.sf(chi, dfc))
    bad = bool(pv < alpha)
    nums = M(
        "M = {m}, chi-squared({df}) = {c}, {p}",
        "M = {m}, chi-kuadrat({df}) = {c}, {p}",
        m=num(m_stat),
        df=num(dfc, 0),
        c=num(chi),
        p=pp(pv),
    )
    return make(
        test="Box's M test (equal covariance matrices)",
        test_id="Uji Box's M (kesamaan matriks kovarians)",
        key="box_m",
        statistic=chi,
        p_value=pv,
        alpha=alpha,
        significant=bad,
        statistic_name="chi-squared",
        statistic_name_id="chi-kuadrat",
        kind="assumption",
        checks=M(
            "Whether the outcomes vary and move together in the same way in every group.",
            "Apakah variabel hasil bervariasi dan bergerak bersama dengan cara yang sama di setiap kelompok.",
        ),
        null=M(
            "all groups have the same covariance matrix",
            "semua kelompok memiliki matriks kovarians yang sama",
        ),
        verdict=(
            M(
                "The groups' covariance matrices differ ({nums}, below {a}).",
                "Matriks kovarians kelompok berbeda ({nums}, di bawah {a}).",
                nums=nums,
                a=f"{alpha:g}",
            )
            if bad
            else M(
                "No clear sign that the covariance matrices differ ({nums}).",
                "Tidak ada tanda jelas bahwa matriks kovarians berbeda ({nums}).",
                nums=nums,
            )
        ),
        meaning=(
            M(
                "With unequal group sizes this can make Wilks' lambda unreliable; Pillai's trace holds up best.",
                "Dengan ukuran kelompok yang tidak sama, hal ini bisa membuat Wilks' lambda kurang andal; "
                "Pillai's trace paling tahan.",
            )
            if bad
            else M(
                "The MANOVA assumption of equal covariances looks fine.",
                "Asumsi MANOVA tentang kesamaan kovarians tampak terpenuhi.",
            )
        ),
        next_step=(
            M(
                "Read Pillai's trace (the default here). If group sizes are equal, MANOVA is robust to this.",
                "Baca Pillai's trace (bawaan di sini). Jika ukuran kelompok sama, MANOVA tahan terhadap ini.",
            )
            if bad
            else M("No change needed.", "Tidak perlu perubahan.")
        ),
        details={"M": m_stat, "df": dfc, "groups": g},
    )


# ---------------------------------------------------------------------------------------------
# Assumption checks for group comparisons
# ---------------------------------------------------------------------------------------------


def levene(*groups, data=None, y=None, group=None, center: str = "median", alpha: float = 0.05) -> TestResult:
    """Levene's test of equal spreads across groups.

    ``center="median"`` (the default) is the Brown-Forsythe version, which
    works well even when the data are not bell-shaped and matches R's
    ``car::leveneTest``. ``center="mean"`` is Levene's original (SPSS's
    "based on mean"). ``center="trimmed"`` uses 10% trimmed means.
    """
    alpha = check_alpha(alpha)
    if center not in ("median", "mean", "trimmed"):
        raise ValueError("center must be 'median', 'mean' or 'trimmed'.")
    names, samples = samples_from(groups, data, y, group, minimum=2)
    if len(samples) < 2:
        raise ValueError("Levene's test needs at least 2 groups.")
    res = stats.levene(*samples, center=center, proportiontocut=0.1)
    k, N = len(samples), sum(s.size for s in samples)
    return _spread_result(
        "Levene's test (equal spreads)"
        if center == "mean"
        else (
            "Brown-Forsythe test (equal spreads)"
            if center == "median"
            else "Levene's test, trimmed (equal spreads)"
        ),
        "Uji Levene (kesamaan sebaran)"
        if center == "mean"
        else (
            "Uji Brown-Forsythe (kesamaan sebaran)"
            if center == "median"
            else "Uji Levene terpangkas (kesamaan sebaran)"
        ),
        "levene",
        float(res.statistic),
        float(res.pvalue),
        alpha,
        f"F({k - 1}, {N - k})",
        names,
        samples,
    )


def bartlett(*groups, data=None, y=None, group=None, alpha: float = 0.05) -> TestResult:
    """Bartlett's test of equal variances. Powerful for bell-shaped data, but
    misleading when the data are not, so Levene's test is usually safer.
    Matches R ``bartlett.test``."""
    alpha = check_alpha(alpha)
    names, samples = samples_from(groups, data, y, group, minimum=2)
    if len(samples) < 2:
        raise ValueError("Bartlett's test needs at least 2 groups.")
    res = stats.bartlett(*samples)
    return _spread_result(
        "Bartlett's test (equal variances)",
        "Uji Bartlett (kesamaan varians)",
        "bartlett",
        float(res.statistic),
        float(res.pvalue),
        alpha,
        f"K-squared({len(samples) - 1})",
        names,
        samples,
    )


def _spread_result(test, test_id, key, stat, p, alpha, label, names, samples) -> TestResult:
    bad = bool(p < alpha)
    sds = [float(np.std(s, ddof=1)) for s in samples]
    ratio = max(sds) / min(sds) if min(sds) > 0 else float("inf")
    nums = M(
        "{lab} = {s}, {p}; largest SD is {r} times the smallest",
        "{lab} = {s}, {p}; SD terbesar {r} kali SD terkecil",
        lab=label,
        s=num(stat),
        p=pp(p),
        r=num(ratio, 2),
    )
    return make(
        test=test,
        test_id=test_id,
        key=key,
        statistic=stat,
        p_value=p,
        alpha=alpha,
        significant=bad,
        kind="assumption",
        statistic_name=label.split("(")[0],
        checks=M(
            "Whether the groups have the same spread, which the classic t-test and ANOVA assume.",
            "Apakah kelompok memiliki sebaran yang sama, yang diasumsikan uji t klasik dan ANOVA.",
        ),
        null=M("all groups have the same spread", "semua kelompok memiliki sebaran yang sama"),
        verdict=(
            M("The spreads differ ({nums}).", "Sebaran berbeda ({nums}).", nums=nums)
            if bad
            else M(
                "No clear sign that the spreads differ ({nums}).",
                "Tidak ada tanda jelas bahwa sebaran berbeda ({nums}).",
                nums=nums,
            )
        ),
        meaning=(
            M(
                "The classic t-test and ANOVA can give wrong p-values here, especially when group sizes differ.",
                "Uji t klasik dan ANOVA bisa memberi p-value yang keliru di sini, terutama bila ukuran kelompok "
                "berbeda.",
            )
            if bad
            else M(
                "Equal spreads look reasonable. A large sample can flag tiny differences, and a small one can miss "
                "big ones, so the SD ratio is worth a look too.",
                "Sebaran yang sama tampak wajar. Sampel besar bisa menandai selisih kecil dan sampel kecil bisa "
                "melewatkan selisih besar, jadi rasio SD juga layak dilihat.",
            )
        ),
        next_step=(
            M(
                "Use Welch's versions: pm.ttest(a, b) (Welch by default) or pm.anova_oneway(..., "
                "method='welch'), with Games-Howell post-hoc tests.",
                "Pakai versi Welch: pm.ttest(a, b) (Welch secara bawaan) atau pm.anova_oneway(..., "
                "method='welch'), dengan uji post-hoc Games-Howell.",
            )
            if bad
            else M(
                "No change needed. Welch's versions are still a safe default.",
                "Tidak perlu perubahan. Versi Welch tetap pilihan bawaan yang aman.",
            )
        ),
        details={"sds": sds, "sd_ratio": ratio, "groups": names},
    )


def group_assumptions(*groups, data=None, y=None, group=None, alpha: float = 0.05) -> Report:
    """Check what t-tests and ANOVA assume, in one call.

    Runs Shapiro-Wilk in each group (shape), the Brown-Forsythe test (equal
    spreads), and counts outliers (beyond 1.5 IQR from the quartiles).
    With one array it checks that array (for example paired differences).
    """
    alpha = check_alpha(alpha)
    if len(groups) == 1 and not isinstance(groups[0], (dict, pd.DataFrame)) and data is None:
        names, samples = (
            ["values"],
            [np.asarray(groups[0], dtype=float)[np.isfinite(np.asarray(groups[0], dtype=float))]],
        )
    else:
        names, samples = samples_from(groups, data, y, group, minimum=3)
    results: list[Result] = []
    for nm, s in zip(names, samples, strict=True):
        if s.size < 3:
            continue
        sw = stats.shapiro(s)
        bad = bool(sw.pvalue < alpha)
        q1, q3 = np.percentile(s, [25, 75])
        iqr = q3 - q1
        n_out = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        nums = M(
            "W = {w}, {p}, n = {n}, {o} outlier(s)",
            "W = {w}, {p}, n = {n}, {o} pencilan",
            w=num(sw.statistic),
            p=pp(sw.pvalue),
            n=s.size,
            o=n_out,
        )
        results.append(
            make(
                test=f"Shapiro-Wilk test in {nm} (shape)",
                test_id=f"Uji Shapiro-Wilk pada {nm} (bentuk)",
                key="group_shape",
                statistic=float(sw.statistic),
                p_value=float(sw.pvalue),
                alpha=alpha,
                significant=bad,
                kind="assumption",
                statistic_name="W",
                checks=M(
                    "Whether the values in {g} follow a bell shape.",
                    "Apakah nilai pada {g} mengikuti bentuk lonceng.",
                    g=nm,
                ),
                null=M("the values follow a bell shape", "nilai mengikuti bentuk lonceng"),
                verdict=(
                    M(
                        "{g} is not bell-shaped ({nums}).",
                        "{g} tidak berbentuk lonceng ({nums}).",
                        g=nm,
                        nums=nums,
                    )
                    if bad
                    else M(
                        "No clear departure from a bell shape in {g} ({nums}).",
                        "Tidak ada penyimpangan jelas dari bentuk lonceng pada {g} ({nums}).",
                        g=nm,
                        nums=nums,
                    )
                ),
                meaning=(
                    M(
                        "With fewer than about 30 values per group, t-tests and ANOVA can be off. With more, they are "
                        "usually fine because averages become bell-shaped.",
                        "Dengan kurang dari sekitar 30 nilai per kelompok, uji t dan ANOVA bisa meleset. Dengan lebih "
                        "banyak, biasanya aman karena rata-rata menjadi berbentuk lonceng.",
                    )
                    if bad
                    else M(
                        "Shape looks fine for tests on averages.", "Bentuk tampak layak untuk uji rata-rata."
                    )
                ),
                next_step=(
                    M(
                        "With a small group, confirm with the rank-based test (pm.which_test() suggests one). "
                        "Look at outliers before deciding.",
                        "Dengan kelompok kecil, pastikan dengan uji berbasis peringkat (pm.which_test() "
                        "menyarankannya). Lihat pencilan sebelum memutuskan.",
                    )
                    if bad
                    else M("No change needed.", "Tidak perlu perubahan.")
                ),
                details={"outliers": n_out, "n": int(s.size)},
            )
        )
    if len(samples) >= 2:
        results.append(levene(*samples, center="median", alpha=alpha))
        results[-1].details["groups"] = names
    return Report(title="Assumptions for comparing groups", results=results)
