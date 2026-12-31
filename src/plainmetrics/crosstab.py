"""Tests for counts and categories: chi-square, Fisher's exact test, McNemar,
Bowker, Stuart-Maxwell, Cochran's Q, Cochran-Armitage trend, linear-by-linear
association, Cochran-Mantel-Haenszel and the binomial test.

A table can be given as counts (a 2-D array or a pandas crosstab) or built
from two columns of a DataFrame: ``pm.chi_square(df, x="gender", y="choice")``.
Numbers match R: ``chisq.test``, ``fisher.test``, ``mcnemar.test``,
``prop.trend.test``, ``mantelhaen.test``, ``binom.test``, ``coin::lbl_test``,
``coin::mh_test`` and ``rstatix::cochran_qtest``.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from . import _effects as fx
from ._compat import check_alpha
from ._groupdata import check_alternative, check_conf
from ._hints import did_you_mean
from ._twolang import EffectSize, M, TestResult, make, num, pp, size_word


def _table(table=None, data=None, x: str | None = None, y: str | None = None) -> pd.DataFrame:
    """A table of non-negative counts as a DataFrame with row and column labels."""
    if isinstance(table, pd.DataFrame) and x is not None and y is not None:
        data, table = table, None
    if data is not None:
        if x is None or y is None:
            raise ValueError("With a DataFrame of observations, name the two columns: x='...', y='...'.")
        for c in (x, y):
            if c not in data.columns:
                raise KeyError(
                    f"Column {c!r} is not in the data.{did_you_mean(c, data.columns)} Columns: {list(data.columns)}."
                )
        tab = pd.crosstab(data[x], data[y])
    elif isinstance(table, pd.DataFrame):
        tab = table.copy()
    else:
        arr = np.asarray(table)
        if arr.ndim != 2:
            raise ValueError(
                "Give a table of counts with rows and columns (a 2-D array), or data= with x= and y=."
            )
        tab = pd.DataFrame(
            arr,
            index=[f"row {i + 1}" for i in range(arr.shape[0])],
            columns=[f"col {j + 1}" for j in range(arr.shape[1])],
        )
    vals = tab.to_numpy(dtype=float)
    if not np.isfinite(vals).all() or (vals < 0).any() or not np.allclose(vals, np.round(vals)):
        raise ValueError("A table must hold counts: whole numbers of 0 or more.")
    if tab.shape[0] < 2 or tab.shape[1] < 2:
        raise ValueError("A table needs at least 2 rows and 2 columns.")
    if vals.sum() == 0:
        raise ValueError("The table is empty (all counts are 0).")
    return tab


def _cells(tab: pd.DataFrame, expected: np.ndarray) -> pd.DataFrame:
    obs = tab.to_numpy(dtype=float)
    n = obs.sum()
    rp = obs.sum(axis=1, keepdims=True) / n
    cp = obs.sum(axis=0, keepdims=True) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        std = (obs - expected) / np.sqrt(expected)
        adj = (obs - expected) / np.sqrt(expected * (1 - rp) * (1 - cp))
    rows = []
    for i, r in enumerate(tab.index):
        for j, c in enumerate(tab.columns):
            rows.append(
                {
                    "row": str(r),
                    "column": str(c),
                    "observed": int(obs[i, j]),
                    "expected": float(expected[i, j]),
                    "std_residual": float(std[i, j]),
                    "adj_residual": float(adj[i, j]),
                }
            )
    return pd.DataFrame(rows)


def chi_square(
    table=None,
    *,
    data=None,
    x: str | None = None,
    y: str | None = None,
    correction: bool = True,
    method: str = "pearson",
    alpha: float = 0.05,
    conf_level: float = 0.95,
) -> TestResult:
    """Chi-square test of independence: are two categorical variables linked?

    Parameters
    ----------
    table : 2-D counts, or a DataFrame of counts
        Or ``data=`` with ``x=`` and ``y=`` columns of categories.
    correction : bool, default True
        Yates' continuity correction for 2 x 2 tables (R's default).
    method : {"pearson", "likelihood-ratio"}, default "pearson"
        "likelihood-ratio" gives the G-test (SPSS's likelihood ratio row).
    alpha, conf_level : float

    Returns
    -------
    TestResult
        Effect size: Cramer's V (phi for 2 x 2) with CI. ``table`` lists
        observed and expected counts with standardized and adjusted
        residuals: adjusted residuals beyond about 2 mark the cells that
        drive the link.

    Notes
    -----
    Matches R ``chisq.test(tab, correct = ...)``. When more than 20% of
    expected counts are below 5, or any is below 1, the verdict suggests
    :func:`fisher_exact` instead (Cochran, 1954).
    """
    alpha, conf = check_alpha(alpha), check_conf(conf_level)
    if method not in ("pearson", "likelihood-ratio"):
        raise ValueError("method must be 'pearson' or 'likelihood-ratio'.")
    tab = _table(table, data, x, y)
    tab = tab.loc[tab.sum(axis=1) > 0, tab.sum(axis=0) > 0]
    if tab.shape[0] < 2 or tab.shape[1] < 2:
        raise ValueError("After dropping empty rows and columns the table has fewer than 2 rows or columns.")
    obs = tab.to_numpy(dtype=float)
    lam = "log-likelihood" if method == "likelihood-ratio" else None
    use_corr = bool(correction and obs.shape == (2, 2))
    chi, p, dof, expected = stats.chi2_contingency(obs, correction=use_corr, lambda_=lam)
    n = int(obs.sum())
    r, c = obs.shape
    chi_plain = stats.chi2_contingency(obs, correction=False)[0]
    v = fx.cramers_v(float(chi_plain), n, r, c, conf)
    small = float((expected < 5).mean())
    sig = bool(p < alpha)
    label = "G" if lam else "chi-squared"
    nums = M(
        "{lab}({df}) = {c}, {p}, n = {n}",
        "{lab_id}({df}) = {c}, {p}, n = {n}",
        lab=label,
        lab_id="G" if lam else "chi-kuadrat",
        df=int(dof),
        c=num(chi),
        p=pp(p),
        n=n,
    )
    cells = _cells(tab, expected)
    top = cells.reindex(cells["adj_residual"].abs().sort_values(ascending=False).index).iloc[0]
    warn_en = warn_id = ""
    if small > 0.2 or expected.min() < 1:
        warn_en = (
            f" Caution: {num(100 * small, 0)}% of expected counts are below 5, so the chi-square "
            "approximation may be off; use pm.fisher_exact()."
        )
        warn_id = (
            f" Perhatian: {num(100 * small, 0)}% frekuensi harapan di bawah 5, jadi pendekatan chi-kuadrat "
            "bisa meleset; pakai pm.fisher_exact()."
        )
    if sig:
        verdict = M(
            "The two variables are linked ({nums}). The cell furthest from no link: {r} / {c} "
            "(observed {o}, expected {e}).{w}",
            "Kedua variabel berhubungan ({nums}). Sel yang paling jauh dari kondisi tanpa hubungan: {r} / {c} "
            "(teramati {o}, harapan {e}).{w_id}",
            nums=nums,
            r=top["row"],
            c=top["column"],
            o=int(top["observed"]),
            e=num(top["expected"], 1),
            w=warn_en,
            w_id=warn_id,
        )
        meaning = M(
            "The mix of one variable changes across the categories of the other. Cramer's V says how strong the "
            "link is (0 none, 1 complete); here it is {v}.",
            "Komposisi satu variabel berubah di antara kategori variabel lain. Cramer's V menunjukkan kekuatan "
            "hubungan (0 tidak ada, 1 sempurna); di sini {v}.",
            v=num(v.value),
        )
        nxt = M(
            "Report chi-square, df, p and Cramer's V. Look at the adjusted residuals in the table (beyond about "
            "+/-2) to see which cells drive the link; for pairwise group comparisons use "
            "pm.posthoc_proportions().",
            "Laporkan chi-kuadrat, df, p dan Cramer's V. Lihat residual terstandar yang disesuaikan di tabel "
            "(lebih dari sekitar +/-2) untuk melihat sel penyebab hubungan; untuk perbandingan berpasangan "
            "pakai pm.posthoc_proportions().",
        )
    else:
        verdict = M(
            "No clear link between the two variables ({nums}).{w}",
            "Tidak ada hubungan jelas antara kedua variabel ({nums}).{w_id}",
            nums=nums,
            w=warn_en,
            w_id=warn_id,
        )
        meaning = M(
            "The mix of one variable looks about the same in every category of the other. A small sample can "
            "miss a real link.",
            "Komposisi satu variabel tampak serupa di setiap kategori variabel lain. Sampel kecil bisa melewatkan "
            "hubungan yang nyata.",
        )
        nxt = M(
            "Report chi-square, df, p and Cramer's V with its interval.",
            "Laporkan chi-kuadrat, df, p dan Cramer's V beserta selangnya.",
        )
    return make(
        test="Chi-square test of independence" + (" (likelihood ratio)" if lam else ""),
        test_id="Uji chi-kuadrat independensi" + (" (rasio kemungkinan)" if lam else ""),
        key="chi_square",
        statistic=float(chi),
        p_value=float(p),
        alpha=alpha,
        significant=sig,
        statistic_name=label,
        statistic_name_id="G" if lam else "chi-kuadrat",
        checks=M(
            "Whether two categorical variables are linked, by comparing observed counts with the counts "
            "expected if they were not.",
            "Apakah dua variabel kategorik berhubungan, dengan membandingkan frekuensi teramati dengan "
            "frekuensi harapan jika tidak berhubungan.",
        ),
        null=M("the two variables are not linked", "kedua variabel tidak berhubungan"),
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        effect=v,
        table=cells,
        details={
            "df": int(dof),
            "n": n,
            "expected": expected,
            "share_expected_below_5": small,
            "yates": use_corr,
            "crosstab": tab,
        },
    )


def chi_square_gof(
    observed,
    expected=None,
    *,
    probs=None,
    method: str = "pearson",
    alpha: float = 0.05,
) -> TestResult:
    """Chi-square goodness-of-fit: do counts match the shares you expected?

    Parameters
    ----------
    observed : 1-D counts (a list, array or Series with category labels)
    expected : 1-D expected counts, optional
    probs : 1-D expected shares, optional (adding up to 1)
        Give ``expected`` or ``probs``; with neither, every category is
        expected to be equally common.
    method : {"pearson", "likelihood-ratio"}

    Notes
    -----
    Matches R ``chisq.test(x, p = probs)``. Effect size: Cohen's w.
    """
    alpha = check_alpha(alpha)
    labels = [str(i) for i in observed.index] if isinstance(observed, pd.Series) else None
    obs = np.asarray(observed, dtype=float).ravel()
    if obs.size < 2 or (obs < 0).any() or not np.allclose(obs, np.round(obs)):
        raise ValueError("observed must be 2 or more counts (whole numbers of 0 or more).")
    n = obs.sum()
    if expected is not None and probs is not None:
        raise ValueError("Give expected= or probs=, not both.")
    if probs is not None:
        pr = np.asarray(probs, dtype=float).ravel()
        if pr.size != obs.size or (pr < 0).any() or not math.isclose(pr.sum(), 1.0, abs_tol=1e-8):
            raise ValueError("probs must have one share per category, each 0 or more, adding up to 1.")
        exp = pr * n
    elif expected is not None:
        exp = np.asarray(expected, dtype=float).ravel()
        if exp.size != obs.size or (exp <= 0).any():
            raise ValueError("expected must have one positive count per category.")
        exp = exp * n / exp.sum()
    else:
        exp = np.full(obs.size, n / obs.size)
    lam = "log-likelihood" if method == "likelihood-ratio" else None
    res = stats.power_divergence(obs, exp, lambda_=lam)
    w = math.sqrt(float(stats.chisquare(obs, exp).statistic) / n)
    sig = bool(res.pvalue < alpha)
    df = obs.size - 1
    labels = labels or [f"category {i + 1}" for i in range(obs.size)]
    table = pd.DataFrame(
        {
            "category": labels,
            "observed": obs.astype(int),
            "expected": exp,
            "std_residual": (obs - exp) / np.sqrt(exp),
        }
    )
    nums = M(
        "chi-squared({df}) = {c}, {p}, n = {n}",
        "chi-kuadrat({df}) = {c}, {p}, n = {n}",
        df=df,
        c=num(res.statistic),
        p=pp(res.pvalue),
        n=int(n),
    )
    return make(
        test="Chi-square goodness-of-fit test",
        test_id="Uji kecocokan chi-kuadrat",
        key="chi_square_gof",
        statistic=float(res.statistic),
        p_value=float(res.pvalue),
        alpha=alpha,
        significant=sig,
        statistic_name="G" if lam else "chi-squared",
        statistic_name_id="G" if lam else "chi-kuadrat",
        checks=M(
            "Whether the counts in each category match the shares you expected.",
            "Apakah frekuensi tiap kategori sesuai dengan proporsi yang diharapkan.",
        ),
        null=M("the counts follow the expected shares", "frekuensi mengikuti proporsi yang diharapkan"),
        verdict=(
            M(
                "The counts do not match the expected shares ({nums}).",
                "Frekuensi tidak sesuai dengan proporsi yang diharapkan ({nums}).",
                nums=nums,
            )
            if sig
            else M(
                "No clear sign that the counts differ from the expected shares ({nums}).",
                "Tidak ada tanda jelas bahwa frekuensi berbeda dari proporsi yang diharapkan ({nums}).",
                nums=nums,
            )
        ),
        meaning=(
            M(
                "At least one category is more or less common than expected. The residuals in the table show "
                "which (beyond about +/-2).",
                "Setidaknya satu kategori lebih banyak atau lebih sedikit dari harapan. Residual di tabel "
                "menunjukkan yang mana (lebih dari sekitar +/-2).",
            )
            if sig
            else M("The counts are close to what you expected.", "Frekuensi mendekati harapan Anda.")
        ),
        next_step=M(
            "Report chi-square, df, p and Cohen's w. Expected counts below 5 make the test unreliable; "
            "then merge categories or use an exact multinomial test.",
            "Laporkan chi-kuadrat, df, p dan w Cohen. Frekuensi harapan di bawah 5 membuat uji kurang andal; "
            "gabungkan kategori atau pakai uji multinomial eksak.",
        ),
        effect=EffectSize("Cohen's w", w, None, 0.95, size_word(w, fx.W_CUTS), name_id="w Cohen"),
        table=table,
        details={"df": df, "expected": exp, "n": int(n)},
    )


def fisher_exact(
    table=None,
    *,
    data=None,
    x: str | None = None,
    y: str | None = None,
    alternative: str = "two-sided",
    alpha: float = 0.05,
    conf_level: float = 0.95,
) -> TestResult:
    """Fisher's exact test: are two categorical variables linked? Exact, so fine for small counts.

    For a 2 x 2 table it also gives the odds ratio (conditional maximum
    likelihood estimate) with its exact confidence interval, as R's
    ``fisher.test``. Larger tables need scipy 1.15 or newer.
    """
    alpha, conf = check_alpha(alpha), check_conf(conf_level)
    alt = check_alternative(alternative)
    tab = _table(table, data, x, y)
    obs = tab.to_numpy(dtype=np.int64)
    effect = None
    details: dict = {"crosstab": tab}
    if obs.shape == (2, 2):
        res = stats.fisher_exact(obs, alternative=alt)
        p = float(res.pvalue)
        from scipy.stats.contingency import odds_ratio

        orr = odds_ratio(obs, kind="conditional")
        ci = orr.confidence_interval(conf, alternative=alt)
        est = float(orr.statistic)
        effect = EffectSize(
            "odds ratio", est, (float(ci.low), float(ci.high)), conf, None, name_id="rasio odds"
        )
        details["sample_odds_ratio"] = float(res.statistic)
        stat = est
    else:
        if alt != "two-sided":
            raise ValueError("One-sided tests exist only for 2 x 2 tables.")
        p, how = _fisher_rxc(obs)
        details["p_method"] = how
        stat = None
        chi = stats.chi2_contingency(obs, correction=False)[0]
        effect = fx.cramers_v(float(chi), int(obs.sum()), obs.shape[0], obs.shape[1], conf)
    sig = bool(p < alpha)
    nums = M("{p}, n = {n}", "{p}, n = {n}", p=pp(p), n=int(obs.sum()))
    if effect is not None and effect.name == "odds ratio":
        extra = M(
            " Odds ratio {o} ({c}% CI {lo} to {hi}).",
            " Rasio odds {o} (SK {c}% {lo} sampai {hi}).",
            o=num(effect.value),
            c=int(round(conf * 100)),
            lo=num((effect.ci or (math.nan, math.nan))[0]),
            hi=num((effect.ci or (math.nan, math.nan))[1]),
        )
    else:
        extra = M("", "")
    return make(
        test="Fisher's exact test",
        test_id="Uji eksak Fisher",
        key="fisher_exact",
        statistic=stat,
        p_value=p,
        alpha=alpha,
        significant=sig,
        statistic_name="odds ratio",
        statistic_name_id="rasio odds",
        checks=M(
            "Whether two categorical variables are linked, with an exact p-value that works for small counts.",
            "Apakah dua variabel kategorik berhubungan, dengan p-value eksak yang cocok untuk frekuensi kecil.",
        ),
        null=M("the two variables are not linked", "kedua variabel tidak berhubungan"),
        verdict=(
            M(
                "The two variables are linked ({nums}).{x}",
                "Kedua variabel berhubungan ({nums}).{x}",
                nums=nums,
                x=extra,
            )
            if sig
            else M(
                "No clear link between the two variables ({nums}).{x}",
                "Tidak ada hubungan jelas antara kedua variabel ({nums}).{x}",
                nums=nums,
                x=extra,
            )
        ),
        meaning=(
            M(
                "An odds ratio above 1 means the first column is more likely in the first row than in the "
                "second; an interval that excludes 1 agrees with the clear result.",
                "Rasio odds di atas 1 berarti kolom pertama lebih mungkin pada baris pertama daripada baris "
                "kedua; selang yang tidak memuat 1 sejalan dengan hasil yang jelas.",
            )
            if obs.shape == (2, 2)
            else M(
                "The exact test does not rely on large counts, so it is trustworthy even with small cells.",
                "Uji eksak tidak bergantung pada frekuensi besar, jadi tetap dapat dipercaya walau sel kecil.",
            )
        ),
        next_step=M(
            "Report the p-value and the effect size with its interval.",
            "Laporkan p-value dan ukuran efek beserta selangnya.",
        ),
        effect=effect,
        details=details,
    )


def _fisher_rxc(
    obs: np.ndarray, limit: int = 300_000, n_sim: int = 100_000, seed: int = 0
) -> tuple[float, str]:
    """Exact p-value of Fisher's test for an r x c table, as R's ``fisher.test``.

    Every table with the same row and column totals is listed, and the
    p-value adds the probabilities of those no more likely than the observed
    one (with R's relative tolerance of 1e-7). When there are more than
    ``limit`` tables, a seeded Monte Carlo estimate is used instead, as R's
    ``simulate.p.value = TRUE``, and ``details["p_method"]`` says so.
    """
    from scipy.special import gammaln

    obs = obs.astype(np.int64)
    if obs.shape[0] > obs.shape[1]:
        obs = obs.T
    rows, cols = obs.sum(axis=1), obs.sum(axis=0)
    total = int(obs.sum())
    lf = gammaln(np.arange(total + 2) + 1.0)
    const = lf[rows].sum() + lf[cols].sum() - lf[total]
    log_obs = const - lf[obs].sum()
    threshold = log_obs + math.log1p(1e-7)
    state = {"p": 0.0, "count": 0}
    r, c = obs.shape

    def compositions(amount: int, caps: np.ndarray, i: int = 0):
        if i == len(caps) - 1:
            if amount <= caps[i]:
                yield (amount,)
            return
        rest = int(caps[i + 1 :].sum())
        for v in range(max(0, amount - rest), min(int(caps[i]), amount) + 1):
            for tail in compositions(amount - v, caps, i + 1):
                yield (v, *tail)

    class _TooMany(Exception):
        pass

    def walk(j: int, remaining: np.ndarray, acc: float) -> None:
        if j == c - 1:
            state["count"] += 1
            if state["count"] > limit:
                raise _TooMany
            lp = const - acc - lf[remaining].sum()
            if lp <= threshold:
                state["p"] += math.exp(lp)
            return
        for comp in compositions(int(cols[j]), remaining):
            arr = np.asarray(comp)
            walk(j + 1, remaining - arr, acc + lf[arr].sum())

    try:
        walk(0, rows.copy(), 0.0)
        return min(1.0, state["p"]), "exact"
    except _TooMany:
        tables = stats.random_table(rows, cols, seed=seed).rvs(n_sim)
        lps = const - lf[tables].sum(axis=(1, 2))
        hits = int((lps <= threshold).sum())
        return (hits + 1) / (n_sim + 1), f"Monte Carlo ({n_sim} tables, seed {seed})"


def _square(table, data, x, y) -> pd.DataFrame:
    tab = _table(table, data, x, y)
    if tab.shape[0] != tab.shape[1]:
        if data is not None:
            levels = sorted(set(tab.index) | set(tab.columns), key=str)
            tab = tab.reindex(index=levels, columns=levels, fill_value=0)
        else:
            raise ValueError("This test needs a square table: the same categories before and after.")
    return tab


def mcnemar(
    table=None,
    *,
    data=None,
    x: str | None = None,
    y: str | None = None,
    exact: bool | None = None,
    correction: bool = True,
    alpha: float = 0.05,
    conf_level: float = 0.95,
) -> TestResult:
    """McNemar's test: did a yes/no answer change between two measurements of the same cases?

    Parameters
    ----------
    table : 2 x 2 counts (before as rows, after as columns)
        Or ``data=`` with ``x=`` (before) and ``y=`` (after) columns.
    exact : bool, optional
        Use the exact binomial test on the discordant pairs. By default it
        is exact when there are fewer than 25 discordant pairs.
    correction : bool, default True
        Edwards' continuity correction for the chi-square version (R's default).

    Notes
    -----
    Matches R ``mcnemar.test`` (chi-square) and ``binom.test(b, b + c)``
    (exact). Effect size: the odds ratio of the discordant pairs, b / c,
    with an exact interval. For more than 2 categories use :func:`bowker`
    or :func:`stuart_maxwell`.
    """
    alpha, conf = check_alpha(alpha), check_conf(conf_level)
    tab = _square(table, data, x, y)
    if tab.shape != (2, 2):
        raise ValueError("McNemar's test needs a 2 x 2 table; for more categories use pm.bowker().")
    o = tab.to_numpy(dtype=int)
    b, c = int(o[0, 1]), int(o[1, 0])
    if b + c == 0:
        raise ValueError("No case changed its answer, so there is nothing to test.")
    use_exact = (b + c) < 25 if exact is None else bool(exact)
    bt = stats.binomtest(b, b + c, 0.5)
    if use_exact:
        stat = float(b)
        p = float(bt.pvalue)
        name = "Exact McNemar test"
        name_id = "Uji McNemar eksak"
        nums = M("b = {b}, c = {c}, exact {p}", "b = {b}, c = {c}, eksak {p}", b=b, c=c, p=pp(p))
    else:
        stat = (abs(b - c) - (1 if correction else 0)) ** 2 / (b + c)
        p = float(stats.chi2.sf(stat, 1))
        name = "McNemar's test"
        name_id = "Uji McNemar"
        nums = M(
            "chi-squared(1) = {s}, {p}; b = {b}, c = {c}",
            "chi-kuadrat(1) = {s}, {p}; b = {b}, c = {c}",
            s=num(stat),
            p=pp(p),
            b=b,
            c=c,
        )
    ci_p = bt.proportion_ci(conf, method="exact")
    lo = ci_p.low / (1 - ci_p.low) if ci_p.low < 1 else float("inf")
    hi = ci_p.high / (1 - ci_p.high) if ci_p.high < 1 else float("inf")
    oratio = b / c if c > 0 else float("inf")
    g = abs(b / (b + c) - 0.5)
    sig = bool(p < alpha)
    return make(
        test=name,
        test_id=name_id,
        key="mcnemar",
        statistic=stat,
        p_value=p,
        alpha=alpha,
        significant=sig,
        statistic_name="b" if use_exact else "chi-squared",
        statistic_name_id="b" if use_exact else "chi-kuadrat",
        checks=M(
            "Whether a yes/no answer changed between two measurements of the same cases, using only the "
            "cases that changed.",
            "Apakah jawaban ya/tidak berubah antara dua pengukuran pada kasus yang sama, hanya memakai kasus "
            "yang berubah.",
        ),
        null=M("changes in both directions are equally common", "perubahan ke dua arah sama seringnya"),
        verdict=(
            M(
                "The answers changed more in one direction ({nums}).",
                "Jawaban lebih banyak berubah ke satu arah ({nums}).",
                nums=nums,
            )
            if sig
            else M(
                "No clear change in one direction ({nums}).",
                "Tidak ada perubahan jelas ke satu arah ({nums}).",
                nums=nums,
            )
        ),
        meaning=M(
            "{b} cases moved from the first row to the second column and {c} the other way; the odds ratio "
            "b/c is {o}.",
            "{b} kasus berpindah dari baris pertama ke kolom kedua dan {c} sebaliknya; rasio odds b/c adalah "
            "{o}.",
            b=b,
            c=c,
            o=num(oratio),
        ),
        next_step=M(
            "Report the two discordant counts, the p-value and the odds ratio with its interval.",
            "Laporkan kedua frekuensi diskordan, p-value dan rasio odds beserta selangnya.",
        ),
        effect=EffectSize("odds ratio (b/c)", oratio, (lo, hi), conf, None, name_id="rasio odds (b/c)"),
        effects=[EffectSize("Cohen's g", g, None, conf, size_word(g, (0.05, 0.15, 0.25)), name_id="g Cohen")],
        details={"b": b, "c": c, "exact": use_exact, "crosstab": tab},
    )


def bowker(table=None, *, data=None, x=None, y=None, alpha: float = 0.05) -> TestResult:
    """Bowker's test of symmetry: did answers with 3+ categories change between two measurements?

    Extends McNemar's test to square tables. Matches R ``mcnemar.test`` on a
    k x k table (no continuity correction is used for k > 2).
    """
    alpha = check_alpha(alpha)
    tab = _square(table, data, x, y)
    o = tab.to_numpy(dtype=float)
    k = o.shape[0]
    stat, df = 0.0, 0
    for i in range(k):
        for j in range(i + 1, k):
            s = o[i, j] + o[j, i]
            if s > 0:
                stat += (o[i, j] - o[j, i]) ** 2 / s
                df += 1
    if df == 0:
        raise ValueError("No case changed category, so there is nothing to test.")
    p = float(stats.chi2.sf(stat, df))
    sig = bool(p < alpha)
    nums = M("chi-squared({df}) = {s}, {p}", "chi-kuadrat({df}) = {s}, {p}", df=df, s=num(stat), p=pp(p))
    return make(
        test="Bowker's test of symmetry",
        test_id="Uji simetri Bowker",
        key="bowker",
        statistic=stat,
        p_value=p,
        alpha=alpha,
        significant=sig,
        statistic_name="chi-squared",
        statistic_name_id="chi-kuadrat",
        checks=M(
            "Whether moves between categories are balanced: as many cases go from A to B as from B to A, "
            "for every pair of categories.",
            "Apakah perpindahan antar kategori seimbang: kasus dari A ke B sama banyak dengan dari B ke A, "
            "untuk setiap pasangan kategori.",
        ),
        null=M("the table is symmetric", "tabel simetris"),
        verdict=(
            M(
                "Moves between categories are not balanced ({nums}).",
                "Perpindahan antar kategori tidak seimbang ({nums}).",
                nums=nums,
            )
            if sig
            else M(
                "No clear imbalance in moves between categories ({nums}).",
                "Tidak ada ketidakseimbangan jelas dalam perpindahan antar kategori ({nums}).",
                nums=nums,
            )
        ),
        meaning=M(
            "Cases tend to move in a particular direction between the two measurements.",
            "Kasus cenderung berpindah ke arah tertentu di antara dua pengukuran.",
        )
        if sig
        else M(
            "Moves in both directions look about equally common.",
            "Perpindahan ke dua arah tampak sama seringnya.",
        ),
        next_step=M(
            "Look at the off-diagonal cells to see which moves dominate. pm.stuart_maxwell() tests whether "
            "the overall shares changed.",
            "Lihat sel di luar diagonal untuk melihat perpindahan mana yang dominan. pm.stuart_maxwell() "
            "menguji apakah proporsi keseluruhan berubah.",
        ),
        details={"df": df, "crosstab": tab},
    )


def stuart_maxwell(table=None, *, data=None, x=None, y=None, alpha: float = 0.05) -> TestResult:
    """Stuart-Maxwell test of marginal homogeneity: did the overall shares of 3+ categories change?

    Matches ``coin::mh_test`` (asymptotic).
    """
    alpha = check_alpha(alpha)
    tab = _square(table, data, x, y)
    o = tab.to_numpy(dtype=float)
    k = o.shape[0]
    d = (o.sum(axis=1) - o.sum(axis=0))[:-1]
    S = np.zeros((k - 1, k - 1))
    for i in range(k - 1):
        for j in range(k - 1):
            S[i, j] = (o.sum(axis=1)[i] + o.sum(axis=0)[i] - 2 * o[i, i]) if i == j else -(o[i, j] + o[j, i])
    try:
        stat = float(d @ np.linalg.solve(S, d))
    except np.linalg.LinAlgError as err:
        raise ValueError("The test cannot be computed: some category never changes.") from err
    df = k - 1
    p = float(stats.chi2.sf(stat, df))
    sig = bool(p < alpha)
    nums = M("chi-squared({df}) = {s}, {p}", "chi-kuadrat({df}) = {s}, {p}", df=df, s=num(stat), p=pp(p))
    return make(
        test="Stuart-Maxwell test (marginal homogeneity)",
        test_id="Uji Stuart-Maxwell (homogenitas marginal)",
        key="stuart_maxwell",
        statistic=stat,
        p_value=p,
        alpha=alpha,
        significant=sig,
        statistic_name="chi-squared",
        statistic_name_id="chi-kuadrat",
        checks=M(
            "Whether the share of each category changed between two measurements of the same cases.",
            "Apakah proporsi tiap kategori berubah antara dua pengukuran pada kasus yang sama.",
        ),
        null=M("the shares are the same at both measurements", "proporsi sama pada kedua pengukuran"),
        verdict=(
            M("The shares changed ({nums}).", "Proporsi berubah ({nums}).", nums=nums)
            if sig
            else M(
                "No clear change in the shares ({nums}).",
                "Tidak ada perubahan jelas pada proporsi ({nums}).",
                nums=nums,
            )
        ),
        meaning=M(
            "Compare the row and column totals to see which categories grew or shrank.",
            "Bandingkan total baris dan kolom untuk melihat kategori yang bertambah atau berkurang.",
        ),
        next_step=M(
            "Report chi-square, df and p with the shares at both measurements.",
            "Laporkan chi-kuadrat, df dan p beserta proporsi pada kedua pengukuran.",
        ),
        details={"df": df, "crosstab": tab},
    )


def cochran_q(data, *, alpha: float = 0.05) -> TestResult:
    """Cochran's Q test: did the share of "yes" differ across 3+ conditions for the same cases?

    Parameters
    ----------
    data : 2-D array or DataFrame of 0/1 values
        One row per case, one column per condition.

    Notes
    -----
    Matches ``rstatix::cochran_qtest``. Effect size: Kendall's W
    (Q / (n (k - 1))), as ``rstatix::cochran_qtest`` reports via Serlin and
    others (1982). Follow a clear result with pairwise McNemar tests
    (:func:`plainmetrics.posthoc_cochran`).
    """
    alpha = check_alpha(alpha)
    df = pd.DataFrame(data).dropna()
    names = [str(c) for c in df.columns]
    x = df.to_numpy(dtype=float)
    if not np.isin(x, (0, 1)).all():
        raise ValueError("Cochran's Q needs 0/1 values (no/yes).")
    n, k = x.shape
    if k < 2 or n < 2:
        raise ValueError("Cochran's Q needs at least 2 conditions and 2 cases.")
    col = x.sum(axis=0)
    row = x.sum(axis=1)
    tot = x.sum()
    denom = k * tot - (row**2).sum()
    if denom == 0:
        raise ValueError("Every case gave the same answer in every condition, so Q cannot be computed.")
    q = (k - 1) * (k * (col**2).sum() - tot**2) / denom
    p = float(stats.chi2.sf(q, k - 1))
    w = q / (n * (k - 1))
    sig = bool(p < alpha)
    shares = col / n
    nums = M("Q({df}) = {q}, {p}, n = {n}", "Q({df}) = {q}, {p}, n = {n}", df=k - 1, q=num(q), p=pp(p), n=n)
    table = pd.DataFrame({"condition": names, "yes": col.astype(int), "share_yes": shares})
    return make(
        test="Cochran's Q test",
        test_id="Uji Q Cochran",
        key="cochran_q",
        statistic=float(q),
        p_value=p,
        alpha=alpha,
        significant=sig,
        statistic_name="Q",
        checks=M(
            "Whether the share of yes answers differs across {k} conditions measured on the same cases.",
            "Apakah proporsi jawaban ya berbeda di antara {k} kondisi yang diukur pada kasus yang sama.",
            k=k,
        ),
        null=M("the share of yes is the same in every condition", "proporsi ya sama di setiap kondisi"),
        verdict=(
            M(
                "The share of yes differs across conditions ({nums}).",
                "Proporsi ya berbeda di antara kondisi ({nums}).",
                nums=nums,
            )
            if sig
            else M(
                "No clear difference in the share of yes across conditions ({nums}).",
                "Tidak ada perbedaan jelas pada proporsi ya di antara kondisi ({nums}).",
                nums=nums,
            )
        ),
        meaning=M(
            "The shares range from {lo} to {hi}.",
            "Proporsi berkisar dari {lo} sampai {hi}.",
            lo=num(shares.min()),
            hi=num(shares.max()),
        ),
        next_step=(
            M(
                "See which conditions differ with pairwise McNemar tests: pm.posthoc_cochran(data).",
                "Lihat kondisi mana yang berbeda dengan uji McNemar berpasangan: pm.posthoc_cochran(data).",
            )
            if sig
            else M("Report Q, df and p with the shares.", "Laporkan Q, df dan p beserta proporsinya.")
        ),
        effect=EffectSize("Kendall's W", float(w), None, 0.95, size_word(w, fx.W_CUTS), name_id="W Kendall"),
        table=table,
        details={"df": k - 1, "n": n},
    )


def cochran_armitage(
    table=None, *, data=None, x=None, y=None, scores=None, alpha: float = 0.05
) -> TestResult:
    """Cochran-Armitage test for trend: does the share of "yes" rise or fall across ordered groups?

    Parameters
    ----------
    table : 2 x k or k x 2 counts
        The k groups must be in their natural order (for example low,
        medium, high). Or ``data=`` with ``x=`` (ordered groups) and ``y=``
        (yes/no) columns.
    scores : list of numbers, optional
        Scores for the groups; 1, 2, ..., k by default.

    Notes
    -----
    Matches R ``prop.trend.test`` (chi-square with 1 df). The first
    category of the yes/no variable counts as "yes".
    """
    alpha = check_alpha(alpha)
    tab = _table(table, data, x, y)
    o = tab.to_numpy(dtype=float)
    if o.shape[1] == 2 and o.shape[0] > 2:
        o, groups = o.T, [str(i) for i in tab.index]
    elif o.shape[0] == 2:
        groups = [str(c) for c in tab.columns]
    else:
        raise ValueError("The trend test needs a 2 x k table: yes/no by k ordered groups.")
    k = o.shape[1]
    sc = np.arange(1, k + 1, dtype=float) if scores is None else np.asarray(scores, dtype=float)
    if sc.size != k:
        raise ValueError(f"scores needs one number per group ({k}).")
    yes, n = o[0], o.sum(axis=0)
    N, R = n.sum(), yes.sum()
    pbar = R / N
    t = (sc * (yes - n * pbar)).sum()
    var = pbar * (1 - pbar) * ((n * sc**2).sum() - (n * sc).sum() ** 2 / N)
    stat = t**2 / var
    z = t / math.sqrt(var)
    p = float(stats.chi2.sf(stat, 1))
    sig = bool(p < alpha)
    share = yes / n
    direction_en = "rises" if z > 0 else "falls"
    direction_id = "naik" if z > 0 else "turun"
    nums = M(
        "chi-squared(1) = {s}, z = {z}, {p}",
        "chi-kuadrat(1) = {s}, z = {z}, {p}",
        s=num(stat),
        z=num(z),
        p=pp(p),
    )
    return make(
        test="Cochran-Armitage test for trend",
        test_id="Uji tren Cochran-Armitage",
        key="cochran_armitage",
        statistic=float(stat),
        p_value=p,
        alpha=alpha,
        significant=sig,
        statistic_name="chi-squared",
        statistic_name_id="chi-kuadrat",
        checks=M(
            "Whether the share of the first category steadily rises or falls across ordered groups.",
            "Apakah proporsi kategori pertama naik atau turun secara teratur di antara kelompok berurutan.",
        ),
        null=M(
            "the share is the same in every group (no trend)",
            "proporsinya sama di setiap kelompok (tanpa tren)",
        ),
        verdict=(
            M(
                "The share {d} across the ordered groups ({nums}).",
                "Proporsi {d_id} di sepanjang kelompok berurutan ({nums}).",
                d=direction_en,
                d_id=direction_id,
                nums=nums,
            )
            if sig
            else M(
                "No clear trend across the ordered groups ({nums}).",
                "Tidak ada tren jelas di sepanjang kelompok berurutan ({nums}).",
                nums=nums,
            )
        ),
        meaning=M(
            "The shares go from {a} in the first group to {b} in the last. A trend test has more power than "
            "a chi-square test when the groups have a natural order.",
            "Proporsi bergerak dari {a} pada kelompok pertama ke {b} pada kelompok terakhir. Uji tren lebih "
            "kuat daripada uji chi-kuadrat bila kelompok memiliki urutan alami.",
            a=num(share[0]),
            b=num(share[-1]),
        ),
        next_step=M(
            "Report chi-square (or z), p and the share in each group.",
            "Laporkan chi-kuadrat (atau z), p dan proporsi tiap kelompok.",
        ),
        table=pd.DataFrame({"group": groups, "yes": yes.astype(int), "n": n.astype(int), "share": share}),
        details={"z": float(z), "scores": sc.tolist()},
    )


def linear_by_linear(table=None, *, data=None, x=None, y=None, alpha: float = 0.05) -> TestResult:
    """Linear-by-linear association (Mantel-Haenszel chi-square for trend): are two ordered
    categorical variables linked in a straight-line way?

    Uses scores 1, 2, ... for rows and columns in their given order. It is the
    "Linear-by-Linear Association" row of SPSS's chi-square table:
    M^2 = (N - 1) r^2. Matches ``coin::lbl_test`` (asymptotic, scores 1..k).
    """
    alpha = check_alpha(alpha)
    tab = _table(table, data, x, y)
    o = tab.to_numpy(dtype=float)
    u = np.arange(1, o.shape[0] + 1, dtype=float)
    v = np.arange(1, o.shape[1] + 1, dtype=float)
    N = o.sum()
    ri, cj = o.sum(axis=1), o.sum(axis=0)
    mu, mv = (u * ri).sum() / N, (v * cj).sum() / N
    cov = (np.outer(u - mu, v - mv) * o).sum()
    su = math.sqrt(((u - mu) ** 2 * ri).sum())
    sv = math.sqrt(((v - mv) ** 2 * cj).sum())
    r = cov / (su * sv)
    stat = (N - 1) * r**2
    p = float(stats.chi2.sf(stat, 1))
    sig = bool(p < alpha)
    nums = M(
        "M-squared(1) = {s}, r = {r}, {p}", "M-kuadrat(1) = {s}, r = {r}, {p}", s=num(stat), r=num(r), p=pp(p)
    )
    return make(
        test="Linear-by-linear association",
        test_id="Asosiasi linear-dengan-linear",
        key="linear_by_linear",
        statistic=float(stat),
        p_value=p,
        alpha=alpha,
        significant=sig,
        statistic_name="M-squared",
        statistic_name_id="M-kuadrat",
        checks=M(
            "Whether two ordered categorical variables move together (higher with higher, or higher with "
            "lower).",
            "Apakah dua variabel kategorik berurutan bergerak bersama (tinggi dengan tinggi, atau tinggi "
            "dengan rendah).",
        ),
        null=M(
            "there is no straight-line link between the two orders",
            "tidak ada hubungan garis lurus antara kedua urutan",
        ),
        verdict=(
            M(
                "The two ordered variables move together ({nums}).",
                "Kedua variabel berurutan bergerak bersama ({nums}).",
                nums=nums,
            )
            if sig
            else M(
                "No clear straight-line link between the two ordered variables ({nums}).",
                "Tidak ada hubungan garis lurus yang jelas antara kedua variabel berurutan ({nums}).",
                nums=nums,
            )
        ),
        meaning=M(
            "r = {r} is the correlation of the category scores; positive means higher goes with higher.",
            "r = {r} adalah korelasi skor kategori; positif berarti tinggi berpasangan dengan tinggi.",
            r=num(r),
        ),
        next_step=M(
            "For ordered categories also consider Kendall's tau-b or Spearman's rho (pm.kendall, "
            "pm.spearman).",
            "Untuk kategori berurutan pertimbangkan juga tau-b Kendall atau rho Spearman (pm.kendall, "
            "pm.spearman).",
        ),
        effect=EffectSize("r", float(r), None, 0.95, size_word(r, fx.R_CUTS)),
        details={"crosstab": tab},
    )


def cochran_mantel_haenszel(
    tables, *, correction: bool = True, alpha: float = 0.05, conf_level: float = 0.95
) -> TestResult:
    """Cochran-Mantel-Haenszel test: are two yes/no variables linked after controlling for a third (strata)?

    Parameters
    ----------
    tables : list of 2 x 2 counts, or a 2 x 2 x K array
        One 2 x 2 table per stratum (for example per branch or per year).
    correction : bool, default True
        Continuity correction (R's default).

    Notes
    -----
    Matches R ``mantelhaen.test`` for 2 x 2 x K tables, including the
    Mantel-Haenszel common odds ratio and its interval. The Breslow-Day test
    in ``details`` checks whether the odds ratio is the same in every
    stratum (statsmodels ``StratifiedTable``).
    """
    from statsmodels.stats.contingency_tables import StratifiedTable

    alpha, conf = check_alpha(alpha), check_conf(conf_level)
    arr = np.asarray(tables, dtype=float)
    if arr.ndim == 3 and arr.shape[:2] != (2, 2) and arr.shape[1:] == (2, 2):
        arr = np.moveaxis(arr, 0, -1)
    if arr.ndim != 3 or arr.shape[:2] != (2, 2):
        raise ValueError("Give one 2 x 2 table per stratum: a list of 2 x 2 tables or a 2 x 2 x K array.")
    a = arr[0, 0]
    n1, n2 = arr[0].sum(axis=0), arr[1].sum(axis=0)
    m1, m2 = arr[:, 0].sum(axis=0), arr[:, 1].sum(axis=0)
    t = arr.sum(axis=(0, 1))
    ea = n1 * m1 / t
    va = n1 * n2 * m1 * m2 / (t**2 * (t - 1))
    delta = abs(a.sum() - ea.sum())
    yates = min(0.5, delta) if correction else 0.0
    stat = (delta - yates) ** 2 / va.sum()
    p = float(stats.chi2.sf(stat, 1))
    st = StratifiedTable([arr[:, :, k] for k in range(arr.shape[2])])
    orr = float(st.oddsratio_pooled)
    lo, hi = st.oddsratio_pooled_confint(alpha=1 - conf)
    bd = st.test_equal_odds()
    sig = bool(p < alpha)
    nums = M(
        "chi-squared(1) = {s}, {p}; common odds ratio {o} ({c}% CI {lo} to {hi})",
        "chi-kuadrat(1) = {s}, {p}; rasio odds gabungan {o} (SK {c}% {lo} sampai {hi})",
        s=num(stat),
        p=pp(p),
        o=num(orr),
        c=int(round(conf * 100)),
        lo=num(lo),
        hi=num(hi),
    )
    return make(
        test="Cochran-Mantel-Haenszel test",
        test_id="Uji Cochran-Mantel-Haenszel",
        key="cmh",
        statistic=float(stat),
        p_value=p,
        alpha=alpha,
        significant=sig,
        statistic_name="chi-squared",
        statistic_name_id="chi-kuadrat",
        checks=M(
            "Whether two yes/no variables are linked within strata (for example within each branch), "
            "combining the strata into one test.",
            "Apakah dua variabel ya/tidak berhubungan di dalam strata (misalnya di tiap cabang), dengan "
            "menggabungkan strata menjadi satu uji.",
        ),
        null=M(
            "the common odds ratio is 1 (no link within strata)",
            "rasio odds gabungan sama dengan 1 (tanpa hubungan di dalam strata)",
        ),
        verdict=(
            M(
                "The two variables are linked after allowing for the strata ({nums}).",
                "Kedua variabel berhubungan setelah memperhitungkan strata ({nums}).",
                nums=nums,
            )
            if sig
            else M(
                "No clear link after allowing for the strata ({nums}).",
                "Tidak ada hubungan jelas setelah memperhitungkan strata ({nums}).",
                nums=nums,
            )
        ),
        meaning=M(
            "The common odds ratio summarizes the link inside the strata. Breslow-Day {p} checks whether it "
            "is the same in every stratum; if not, report the strata separately.",
            "Rasio odds gabungan merangkum hubungan di dalam strata. Breslow-Day {p} memeriksa apakah nilainya "
            "sama di setiap stratum; jika tidak, laporkan tiap stratum terpisah.",
            p=pp(bd.pvalue),
        ),
        next_step=M(
            "Report chi-square, p and the common odds ratio with its interval.",
            "Laporkan chi-kuadrat, p dan rasio odds gabungan beserta selangnya.",
        ),
        effect=EffectSize(
            "common odds ratio", orr, (float(lo), float(hi)), conf, None, name_id="rasio odds gabungan"
        ),
        details={
            "breslow_day_statistic": float(bd.statistic),
            "breslow_day_p": float(bd.pvalue),
            "strata": arr.shape[2],
        },
    )


def binomial_test(
    successes: int,
    n: int,
    p: float = 0.5,
    *,
    alternative: str = "two-sided",
    alpha: float = 0.05,
    conf_level: float = 0.95,
) -> TestResult:
    """Exact binomial test: is a share different from a target share ``p``?

    Matches R ``binom.test(successes, n, p)``, with the Clopper-Pearson interval.
    """
    alpha, conf = check_alpha(alpha), check_conf(conf_level)
    alt = check_alternative(alternative)
    if not (0 <= successes <= n) or n < 1 or int(successes) != successes or int(n) != n:
        raise ValueError("successes and n must be whole numbers with 0 <= successes <= n and n >= 1.")
    if not 0 < p < 1:
        raise ValueError("p must be between 0 and 1.")
    res = stats.binomtest(int(successes), int(n), p, alternative=alt)
    ci = res.proportion_ci(conf, method="exact")
    share = successes / n
    h = 2 * math.asin(math.sqrt(share)) - 2 * math.asin(math.sqrt(p))
    sig = bool(res.pvalue < alpha)
    nums = M(
        "{s} of {n} ({sh}), {c}% CI {lo} to {hi}, {pv}",
        "{s} dari {n} ({sh}), SK {c}% {lo} sampai {hi}, {pv}",
        s=int(successes),
        n=int(n),
        sh=num(share),
        c=int(round(conf * 100)),
        lo=num(ci.low),
        hi=num(ci.high),
        pv=pp(res.pvalue),
    )
    return make(
        test="Exact binomial test",
        test_id="Uji binomial eksak",
        key="binomial_test",
        statistic=float(successes),
        p_value=float(res.pvalue),
        alpha=alpha,
        significant=sig,
        statistic_name="successes",
        statistic_name_id="sukses",
        checks=M(
            "Whether the share of successes differs from {p}.",
            "Apakah proporsi sukses berbeda dari {p}.",
            p=num(p),
        ),
        null=M("the true share is {p}", "proporsi sebenarnya {p}", p=num(p)),
        verdict=(
            M(
                "The share differs from {p} ({nums}).",
                "Proporsi berbeda dari {p} ({nums}).",
                p=num(p),
                nums=nums,
            )
            if sig
            else M(
                "No clear sign that the share differs from {p} ({nums}).",
                "Tidak ada tanda jelas bahwa proporsi berbeda dari {p} ({nums}).",
                p=num(p),
                nums=nums,
            )
        ),
        meaning=M(
            "The interval shows the range of true shares that fit the data.",
            "Selang menunjukkan rentang proporsi sebenarnya yang sesuai dengan data.",
        ),
        next_step=M(
            "Report the share, its interval and the p-value.", "Laporkan proporsi, selangnya dan p-value."
        ),
        effect=EffectSize("Cohen's h", h, None, conf, size_word(h, fx.D_CUTS), name_id="h Cohen"),
        details={"ci": (float(ci.low), float(ci.high)), "share": share, "alternative": alt},
    )
