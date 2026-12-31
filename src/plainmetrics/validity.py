"""Validity of a questionnaire: content, criterion and nomological validity (added in 0.5.0).

Content validity asks experts whether each item fits the idea it should measure:

* :func:`content_validity` - item and scale content validity index (I-CVI, S-CVI/Ave, S-CVI/UA) with the
  modified kappa of Polit, Beck and Owen (2007);
* :func:`lawshe_cvr` - Lawshe's (1975) content validity ratio with the exact critical values of Ayre and
  Scally (2014);
* :func:`aikens_v` - Aiken's (1985) V with the score interval of Penfield and Giacobbi (2004) and an exact
  p-value.

Criterion and nomological validity use answers from respondents:

* :func:`criterion_validity` - how strongly the scale goes with an outside criterion (concurrent or
  predictive), and whether it adds to other predictors (incremental validity);
* :func:`nomological_validity` - whether the scale relates to other constructs in the directions theory
  predicts (Cronbach & Meehl, 1955).

Every number is checked in ``tests/test_validity.py`` against the published tables, SciPy, statsmodels and R
(``tests/reference/validity.R``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ._i18n import LABELS as _LABELS
from ._msgresult import M, MsgResult, make_result

for _en, _id in {
    "S-CVI/Ave": "S-CVI/Ave",
    "CVI": "CVI",
    "mean V": "rata-rata V",
    "share supported": "proporsi yang didukung",
}.items():
    _LABELS["id"].setdefault(_en, _id)

__all__ = ["content_validity", "lawshe_cvr", "aikens_v", "criterion_validity", "nomological_validity"]


# ---------------------------------------------------------------------------------------------------
# Input checks shared by the expert-rating functions
# ---------------------------------------------------------------------------------------------------


def _ratings(ratings: Any, low: int, high: int, what: str) -> pd.DataFrame:
    """Experts in rows, items in columns, whole numbers from ``low`` to ``high`` (NaN allowed)."""
    if isinstance(ratings, np.ndarray):
        ratings = pd.DataFrame(
            ratings, columns=[f"item_{i + 1}" for i in range(np.atleast_2d(ratings).shape[1])]
        )
    if not isinstance(ratings, pd.DataFrame):
        raise TypeError(
            f"{what} needs a table with one row per expert and one column per item (a pandas DataFrame)."
        )
    if ratings.shape[1] == 0 or ratings.shape[0] == 0:
        raise ValueError(f"{what} needs at least one expert (row) and one item (column).")
    bad = [str(c) for c in ratings.columns if not pd.api.types.is_numeric_dtype(ratings[c])]
    if bad:
        raise TypeError(
            f"These columns are not numbers: {', '.join(bad)}. Code the ratings as {low} to {high}."
        )
    values = ratings.to_numpy(dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError(f"{what}: every rating is empty.")
    if np.any(finite != np.round(finite)) or finite.min() < low or finite.max() > high:
        raise ValueError(
            f"{what}: ratings must be whole numbers from {low} to {high}; found values from "
            f"{finite.min():g} to {finite.max():g}. Check the coding or pass the right scale."
        )
    if np.any(np.isinf(values)):
        raise ValueError(f"{what}: ratings contain infinite values.")
    out = ratings.copy()
    out.columns = [str(c) for c in out.columns]
    return out


def _check_alpha(alpha: float) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0 < float(alpha) < 0.5:
        raise ValueError(f"alpha must be a number between 0 and 0.5, such as 0.05, not {alpha!r}.")
    return float(alpha)


def _check_level(ci: float) -> float:
    if isinstance(ci, bool) or not isinstance(ci, (int, float)) or not 0.5 <= float(ci) < 1:
        raise ValueError(f"ci must be a number from 0.5 to below 1, such as 0.95, not {ci!r}.")
    return float(ci)


def _names(items: Sequence[str], limit: int = 6) -> str:
    shown = list(items[:limit])
    more = len(items) - len(shown)
    return ", ".join(shown) + (f" and {more} more" if more > 0 else "")


def _names_id(items: Sequence[str], limit: int = 6) -> str:
    shown = list(items[:limit])
    more = len(items) - len(shown)
    return ", ".join(shown) + (f" dan {more} lainnya" if more > 0 else "")


# ---------------------------------------------------------------------------------------------------
# I-CVI, S-CVI and modified kappa
# ---------------------------------------------------------------------------------------------------


def _kappa_band(k: float) -> str:
    """Cicchetti and Sparrow (1981), as used by Polit, Beck and Owen (2007)."""
    if not np.isfinite(k):
        return "n/a"
    if k > 0.74:
        return "excellent"
    if k >= 0.60:
        return "good"
    if k >= 0.40:
        return "fair"
    return "poor"


def icvi_cutoff(n_experts: int) -> float:
    """Lowest acceptable I-CVI: 1.00 with 3-5 experts, 0.78 with 6 or more (Lynn, 1986; Polit & Beck, 2006)."""
    return 1.0 if n_experts <= 5 else 0.78


def content_validity(
    ratings: Any,
    *,
    relevant: Sequence[int] = (3, 4),
    scale: int = 4,
) -> MsgResult:
    """Content validity index (CVI) of a questionnaire from expert ratings.

    Each expert rates each item for relevance, usually on a 4-point scale
    (1 = not relevant, 2 = somewhat relevant, 3 = quite relevant, 4 = highly
    relevant). Ratings of 3 or 4 count as "relevant".

    Parameters
    ----------
    ratings : DataFrame
        One row per expert, one column per item. Empty cells are allowed
        (that expert is left out for that item).
    relevant : sequence of int, default (3, 4)
        The ratings that count as agreement that the item is relevant.
    scale : int, default 4
        Highest rating on the scale (ratings run from 1 to ``scale``).

    Returns
    -------
    MsgResult
        ``details["items"]`` has, per item, the number of experts and of
        "relevant" ratings, the I-CVI, the chance agreement ``pc`` and the
        modified kappa with its rating, and whether the item meets the
        cut-off. ``details["s_cvi_ave"]`` and ``details["s_cvi_ua"]`` hold
        the scale-level indices.

    Notes
    -----
    I-CVI is the share of experts who rate the item relevant. The modified
    kappa adjusts it for chance: ``pc = C(N, A) * 0.5**N`` and
    ``kappa = (I-CVI - pc) / (1 - pc)`` (Polit, Beck & Owen, 2007).
    S-CVI/Ave is the mean I-CVI (0.90 or more is excellent) and S-CVI/UA the
    share of items every expert rated relevant (0.80 or more).
    """
    if isinstance(scale, bool) or not isinstance(scale, (int, np.integer)) or scale < 2:
        raise ValueError(f"scale must be a whole number of 2 or more (the highest rating), not {scale!r}.")
    rel = sorted({int(r) for r in relevant})
    if not rel or rel[0] < 1 or rel[-1] > scale or len(rel) >= scale:
        raise ValueError(
            f"relevant must list some (not all) of the ratings 1 to {scale} that mean 'relevant', such as (3, 4)."
        )
    df = _ratings(ratings, 1, int(scale), "content_validity()")
    rows = []
    for item in df.columns:
        col = df[item].dropna()
        n = int(col.size)
        if n == 0:
            raise ValueError(f"Item {item} has no ratings at all.")
        agree = int(col.isin(rel).sum())
        icvi = agree / n
        pc = math.comb(n, agree) * 0.5**n
        kappa = (icvi - pc) / (1 - pc) if pc < 1 else float("nan")
        rows.append(
            {
                "item": item,
                "experts": n,
                "relevant": agree,
                "i_cvi": icvi,
                "pc": pc,
                "kappa": kappa,
                "kappa_rating": _kappa_band(kappa),
                "meets_cutoff": icvi >= icvi_cutoff(n) - 1e-12,
            }
        )
    table = pd.DataFrame(rows).set_index("item")
    s_ave = float(table["i_cvi"].mean())
    s_ua = float((table["i_cvi"] == 1.0).mean())
    weak = [str(i) for i in table.index[~table["meets_cutoff"]]]
    n_max = int(table["experts"].max())
    if n_max < 3:
        raise ValueError(
            f"Content validity needs at least 3 experts; these ratings have {n_max}. Lynn (1986) advises 3 to 10."
        )
    cut = icvi_cutoff(n_max)
    if not weak and s_ave >= 0.90:
        outcome, problem = "excellent", False
        verdict = M(
            "The experts agree the items fit: every I-CVI meets {cut} and S-CVI/Ave = {ave}.",
            "Para ahli sepakat item-itemnya sesuai: semua I-CVI memenuhi {cut} dan S-CVI/Ave = {ave}.",
            cut=f"{cut:.2f}",
            ave=f"{s_ave:.2f}",
        )
        meaning = M(
            "Each item is judged relevant to what it should measure, so the questionnaire has good content validity.",
            "Setiap item dinilai relevan dengan yang hendak diukur, jadi kuesioner punya validitas isi yang baik.",
        )
        nxt = M(
            "Report the I-CVI per item, S-CVI/Ave and S-CVI/UA (= {ua}), then pilot the questionnaire and check "
            "reliability with pm.reliability().",
            "Laporkan I-CVI tiap item, S-CVI/Ave dan S-CVI/UA (= {ua}), lalu uji coba kuesioner dan periksa "
            "reliabilitas dengan pm.reliability().",
            ua=f"{s_ua:.2f}",
        )
    elif not weak:
        outcome, problem = "acceptable", None
        verdict = M(
            "Every item meets the I-CVI cut-off, but S-CVI/Ave = {ave} is below 0.90.",
            "Semua item memenuhi batas I-CVI, tetapi S-CVI/Ave = {ave} di bawah 0,90.",
            ave=f"{s_ave:.2f}",
        )
        meaning = M(
            "Items pass one by one, yet the experts are not fully convinced about the scale as a whole.",
            "Item lolos satu per satu, tetapi para ahli belum sepenuhnya yakin pada skala secara keseluruhan.",
        )
        nxt = M(
            "Improve the wording of the items with the lowest I-CVI and ask the experts to rate them again.",
            "Perbaiki kalimat item dengan I-CVI terendah dan minta para ahli menilainya lagi.",
        )
    else:
        outcome, problem = "revise", True
        verdict = M(
            "{k} item(s) fall below the I-CVI cut-off of {cut}: {list}.",
            "{k} item di bawah batas I-CVI {cut}: {list_id}.",
            k=str(len(weak)),
            cut=f"{cut:.2f}",
            list=_names(weak),
            list_id=_names_id(weak),
        )
        meaning = M(
            "Too few experts think these items fit what the scale should measure.",
            "Terlalu sedikit ahli yang menilai item-item ini sesuai dengan yang hendak diukur skala.",
        )
        nxt = M(
            "Rewrite or drop these items, then ask the experts again. S-CVI/Ave is {ave} (0.90 or more is the aim).",
            "Tulis ulang atau buang item-item ini, lalu minta penilaian ahli lagi. S-CVI/Ave = {ave} (targetnya "
            "0,90 atau lebih).",
            ave=f"{s_ave:.2f}",
        )
    return make_result(
        key="content_validity",
        name=M("Content validity index (CVI)", "Indeks validitas isi (CVI)"),
        checks=M(
            "Whether experts judge each item relevant (I-CVI, with the modified kappa) and the scale as a whole "
            "(S-CVI/Ave, S-CVI/UA). Cut-offs: I-CVI 1.00 with 3-5 experts, 0.78 with 6 or more; S-CVI/Ave 0.90.",
            "Apakah para ahli menilai tiap item relevan (I-CVI, dengan kappa termodifikasi) dan skala secara "
            "keseluruhan (S-CVI/Ave, S-CVI/UA). Batas: I-CVI 1,00 untuk 3-5 ahli, 0,78 untuk 6 ahli atau lebih; "
            "S-CVI/Ave 0,90.",
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        statistic=s_ave,
        problem=problem,
        statistic_name="S-CVI/Ave",
        outcome=outcome,
        details={"items": table, "s_cvi_ave": s_ave, "s_cvi_ua": s_ua, "weak_items": weak, "cutoff": cut},
    )


# ---------------------------------------------------------------------------------------------------
# Lawshe's content validity ratio
# ---------------------------------------------------------------------------------------------------


def cvr_critical(n_experts: int, alpha: float = 0.05) -> tuple[int, float]:
    """Exact one-tailed critical number of "essential" ratings and CVR (Ayre & Scally, 2014).

    The smallest count ``ne`` with ``P(X >= ne) <= alpha`` for ``X ~ Binomial(N, 0.5)``, and
    ``CVR = (ne - N/2) / (N/2)``.
    """
    n = int(n_experts)
    for ne in range(n + 1):
        if stats.binom.sf(ne - 1, n, 0.5) <= alpha:
            return ne, (ne - n / 2) / (n / 2)
    return n + 1, float("nan")  # no count is rare enough with so few experts


def lawshe_cvr(ratings: Any, *, essential: int = 3, scale: int = 3, alpha: float = 0.05) -> MsgResult:
    """Lawshe's content validity ratio (CVR) for each item.

    Each expert rates each item as 1 = not necessary, 2 = useful but not
    essential, 3 = essential. ``CVR = (ne - N/2) / (N/2)`` where ``ne`` is
    the number of experts who say "essential". An item is kept when its CVR
    reaches the critical value for the number of experts (exact binomial
    values of Ayre & Scally, 2014, which correct Lawshe's original table).

    Parameters
    ----------
    ratings : DataFrame
        One row per expert, one column per item.
    essential : int, default 3
        The rating that means "essential".
    scale : int, default 3
        Highest rating on the scale.
    alpha : float, default 0.05
        One-tailed significance level of the critical value.

    Returns
    -------
    MsgResult
        ``details["items"]`` has ``ne``, ``N``, ``cvr``, ``cvr_critical``
        and ``keep`` per item; ``details["cvi"]`` is the mean CVR of the kept
        items (Lawshe's content validity index).
    """
    a = _check_alpha(alpha)
    if isinstance(scale, bool) or not isinstance(scale, (int, np.integer)) or scale < 2:
        raise ValueError(f"scale must be a whole number of 2 or more, not {scale!r}.")
    if (
        isinstance(essential, bool)
        or not isinstance(essential, (int, np.integer))
        or not 1 <= essential <= scale
    ):
        raise ValueError(f"essential must be one of the ratings 1 to {scale}, not {essential!r}.")
    df = _ratings(ratings, 1, int(scale), "lawshe_cvr()")
    rows = []
    for item in df.columns:
        col = df[item].dropna()
        n = int(col.size)
        if n < 2:
            raise ValueError(f"Item {item} has fewer than 2 ratings; CVR needs a panel of experts.")
        ne = int((col == essential).sum())
        crit_n, crit = cvr_critical(n, a)
        cvr = (ne - n / 2) / (n / 2)
        rows.append(
            {
                "item": item,
                "ne": ne,
                "N": n,
                "cvr": cvr,
                "ne_needed": crit_n,
                "cvr_critical": crit,
                "keep": ne >= crit_n,
            }
        )
    table = pd.DataFrame(rows).set_index("item")
    kept = table[table["keep"]]
    cvi = float(kept["cvr"].mean()) if len(kept) else float("nan")
    drop = [str(i) for i in table.index[~table["keep"]]]
    n_max = int(table["N"].max())
    crit_n, crit = cvr_critical(n_max, a)
    if crit_n > n_max:
        raise ValueError(
            f"With {n_max} experts no item can reach significance at alpha = {a:g}; Lawshe's method needs at "
            "least 5 experts at alpha = 0.05."
        )
    if not drop:
        outcome, problem = "keep_all", False
        verdict = M(
            "Every item is rated essential by enough experts (CVR at least {crit} with {n} experts).",
            "Setiap item dinilai esensial oleh cukup banyak ahli (CVR minimal {crit} dengan {n} ahli).",
            crit=f"{crit:.2f}",
            n=str(n_max),
        )
        meaning = M(
            "More experts call each item essential than chance alone would give.",
            "Lebih banyak ahli menyebut tiap item esensial daripada yang bisa terjadi karena kebetulan.",
        )
        nxt = M(
            "Report the CVR of each item and the CVI (mean CVR) = {cvi}.",
            "Laporkan CVR tiap item dan CVI (rata-rata CVR) = {cvi}.",
            cvi=f"{cvi:.2f}",
        )
    else:
        outcome, problem = "drop_some", True
        verdict = M(
            "{k} item(s) do not reach the critical CVR of {crit}: {list}.",
            "{k} item tidak mencapai CVR kritis {crit}: {list_id}.",
            k=str(len(drop)),
            crit=f"{crit:.2f}",
            list=_names(drop),
            list_id=_names_id(drop),
        )
        meaning = M(
            "Too few experts called these items essential to rule out chance.",
            "Terlalu sedikit ahli yang menyebut item ini esensial untuk menyingkirkan faktor kebetulan.",
        )
        nxt = M(
            "Drop or rewrite these items. The CVI of the items you keep is {cvi}.",
            "Buang atau tulis ulang item-item ini. CVI dari item yang dipertahankan = {cvi}.",
            cvi="n/a" if not np.isfinite(cvi) else f"{cvi:.2f}",
        )
    return make_result(
        key="lawshe_cvr",
        name=M("Lawshe content validity ratio (CVR)", "Rasio validitas isi Lawshe (CVR)"),
        checks=M(
            "Whether more experts rate each item 'essential' than chance would give, using the exact critical "
            "values of Ayre and Scally (2014).",
            "Apakah lebih banyak ahli menilai tiap item 'esensial' daripada karena kebetulan, memakai nilai kritis "
            "eksak dari Ayre dan Scally (2014).",
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        statistic=cvi,
        problem=problem,
        statistic_name="CVI",
        outcome=outcome,
        details={"items": table, "cvi": cvi, "drop": drop, "alpha": a},
    )


# ---------------------------------------------------------------------------------------------------
# Aiken's V
# ---------------------------------------------------------------------------------------------------


def aiken_p(s: int, n: int, k: int) -> float:
    """Exact right-tail probability P(S >= s) when ``n`` raters pick 0..k uniformly at random."""
    dist = np.ones(1)
    one = np.ones(k + 1) / (k + 1)
    for _ in range(n):
        dist = np.convolve(dist, one)
    return float(min(1.0, dist[s:].sum()))


def aiken_interval(v: float, n: int, k: int, level: float) -> tuple[float, float]:
    """Score interval of Penfield and Giacobbi (2004)."""
    z = float(stats.norm.ppf(1 - (1 - level) / 2))
    nk = n * k
    root = z * math.sqrt(4 * nk * v * (1 - v) + z * z)
    lo = (2 * nk * v + z * z - root) / (2 * (nk + z * z))
    hi = (2 * nk * v + z * z + root) / (2 * (nk + z * z))
    return lo, hi


def aikens_v(
    ratings: Any, *, low: int = 1, high: int = 5, ci: float = 0.95, cutoff: float = 0.5
) -> MsgResult:
    """Aiken's V for each item, with a confidence interval and an exact p-value.

    ``V = sum(r - low) / (n * (high - low))`` runs from 0 (every expert gave
    the lowest rating) to 1 (every expert gave the highest).

    Parameters
    ----------
    ratings : DataFrame
        One row per expert, one column per item.
    low, high : int, default 1 and 5
        Lowest and highest rating on the scale.
    ci : float, default 0.95
        Coverage of the score interval (Penfield & Giacobbi, 2004).
    cutoff : float, default 0.5
        An item is kept when the lower limit of its interval is above this
        (Penfield & Giacobbi, 2004; Merino & Livia, 2009, use 0.50 or 0.70).

    Returns
    -------
    MsgResult
        ``details["items"]`` has ``V``, ``ci_low``, ``ci_high``, the exact
        right-tail ``p`` (Aiken, 1985) and ``keep`` per item.
    """
    level = _check_level(ci)
    if not (isinstance(low, (int, np.integer)) and isinstance(high, (int, np.integer))) or high <= low:
        raise ValueError(f"low and high must be whole numbers with low < high, not {low!r} and {high!r}.")
    if isinstance(cutoff, bool) or not isinstance(cutoff, (int, float)) or not 0 <= float(cutoff) < 1:
        raise ValueError(f"cutoff must be a number from 0 to below 1, such as 0.5 or 0.7, not {cutoff!r}.")
    df = _ratings(ratings, int(low), int(high), "aikens_v()")
    k = int(high) - int(low)
    rows = []
    for item in df.columns:
        col = df[item].dropna().astype(int)
        n = int(col.size)
        if n < 2:
            raise ValueError(f"Item {item} has fewer than 2 ratings; Aiken's V needs a panel of experts.")
        s = int((col - int(low)).sum())
        v = s / (n * k)
        lo, hi = aiken_interval(v, n, k, level)
        rows.append(
            {
                "item": item,
                "n": n,
                "V": v,
                "ci_low": lo,
                "ci_high": hi,
                "p": aiken_p(s, n, k),
                "keep": lo > cutoff,
            }
        )
    table = pd.DataFrame(rows).set_index("item")
    drop = [str(i) for i in table.index[~table["keep"]]]
    mean_v = float(table["V"].mean())
    pct = f"{round(level * 100)}"
    if not drop:
        outcome, problem = "keep_all", False
        verdict = M(
            "Every item has a high Aiken's V: the {pct}% lower limits are all above {cut}.",
            "Setiap item punya V Aiken yang tinggi: semua batas bawah {pct}% di atas {cut}.",
            pct=pct,
            cut=f"{cutoff:.2f}",
        )
        meaning = M(
            "The experts rate every item clearly towards the top of the scale.",
            "Para ahli menilai setiap item jelas ke arah atas skala.",
        )
        nxt = M(
            "Report V with its interval for each item (mean V = {mean}).",
            "Laporkan V beserta intervalnya untuk tiap item (rata-rata V = {mean}).",
            mean=f"{mean_v:.2f}",
        )
    else:
        outcome, problem = "drop_some", True
        verdict = M(
            "{k} item(s) have an interval reaching down to {cut} or lower: {list}.",
            "{k} item punya interval yang turun sampai {cut} atau lebih rendah: {list_id}.",
            k=str(len(drop)),
            cut=f"{cutoff:.2f}",
            list=_names(drop),
            list_id=_names_id(drop),
        )
        meaning = M(
            "The experts' ratings of these items are too low or too spread out to call them valid.",
            "Penilaian ahli untuk item ini terlalu rendah atau terlalu menyebar untuk disebut valid.",
        )
        nxt = M(
            "Rewrite or drop these items and ask the experts again; more experts also narrow the intervals.",
            "Tulis ulang atau buang item-item ini lalu minta penilaian ahli lagi; menambah ahli juga mempersempit "
            "interval.",
        )
    return make_result(
        key="aikens_v",
        name=M("Aiken's V (content validity)", "V Aiken (validitas isi)"),
        checks=M(
            "How high the experts rate each item on the {lo}-{hi} scale (0 = all lowest, 1 = all highest), with a "
            "score interval and an exact p-value.",
            "Seberapa tinggi para ahli menilai tiap item pada skala {lo}-{hi} (0 = semua terendah, 1 = semua "
            "tertinggi), dengan interval skor dan p-value eksak.",
            lo=str(low),
            hi=str(high),
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        statistic=mean_v,
        problem=problem,
        statistic_name="mean V",
        outcome=outcome,
        details={"items": table, "drop": drop, "ci": level, "cutoff": float(cutoff)},
    )


# ---------------------------------------------------------------------------------------------------
# Criterion validity
# ---------------------------------------------------------------------------------------------------


def _score(data: pd.DataFrame, cols: str | Sequence[str], what: str) -> pd.Series:
    """One column, or the mean of several item columns (the usual scale score)."""
    names = [cols] if isinstance(cols, str) else [str(c) for c in cols]
    if not names:
        raise ValueError(f"{what} needs at least one column.")
    missing = [c for c in names if c not in data.columns]
    if missing:
        raise KeyError(
            f"Not columns of the data: {', '.join(missing)}. Columns are: {', '.join(map(str, data.columns))}."
        )
    bad = [c for c in names if not pd.api.types.is_numeric_dtype(data[c])]
    if bad:
        raise TypeError(f"These columns are not numbers: {', '.join(bad)}.")
    return data[names].mean(axis=1, skipna=False) if len(names) > 1 else data[names[0]].astype(float)


def _strength(r: float) -> tuple[str, str]:
    a = abs(r)
    if a >= 0.5:
        return "strong", "kuat"
    if a >= 0.3:
        return "moderate", "sedang"
    if a >= 0.1:
        return "weak", "lemah"
    return "negligible", "sangat lemah"


def criterion_validity(
    data: pd.DataFrame,
    measure: str | Sequence[str],
    criterion: str,
    *,
    controls: Sequence[str] | None = None,
    kind: str = "concurrent",
    ci: float = 0.95,
    alpha: float = 0.05,
) -> MsgResult:
    """Criterion validity: does the scale go with an outside criterion it should predict?

    Parameters
    ----------
    data : DataFrame
        One row per respondent.
    measure : str or list of str
        The scale: one column (a score) or several item columns, which are
        averaged into a score.
    criterion : str
        The outside measure, such as sales, a supervisor rating or a later
        outcome (a 0/1 column gives the point-biserial correlation).
    controls : list of str, optional
        Other predictors. Then the result also says how much R-squared the
        scale adds beyond them (incremental validity, F-test).
    kind : {"concurrent", "predictive"}, default "concurrent"
        Whether the criterion was measured at the same time or later; only
        the wording changes.
    ci : float, default 0.95
        Coverage of the Fisher-z interval of the correlation.
    alpha : float, default 0.05
        Significance level.

    Returns
    -------
    MsgResult
        ``details`` holds ``r``, ``ci_low``, ``ci_high``, ``p``, ``n`` and,
        with controls, ``delta_r2``, ``f``, ``p_incremental``.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame with one row per respondent.")
    level = _check_level(ci)
    a = _check_alpha(alpha)
    kd = str(kind).lower()
    if kd not in ("concurrent", "predictive"):
        raise ValueError(f"kind must be 'concurrent' or 'predictive', not {kind!r}.")
    score = _score(data, measure, "measure")
    crit = _score(data, criterion, "criterion")
    ctrl = [str(c) for c in (controls or [])]
    frame = pd.DataFrame({"__score": score, "__crit": crit})
    if ctrl:
        frame = frame.join(pd.DataFrame({c: _score(data, c, "controls") for c in ctrl}))
    frame = frame.dropna()
    n = len(frame)
    if n < 4 + len(ctrl):
        raise ValueError(f"Need more complete rows than {n} for this check.")
    if frame["__score"].std() == 0 or frame["__crit"].std() == 0:
        raise ValueError("The scale score or the criterion has the same value for everyone.")
    res = stats.pearsonr(frame["__score"], frame["__crit"])
    r = float(res.statistic)
    p = float(res.pvalue)
    lo, hi = (float(v) for v in res.confidence_interval(confidence_level=level))
    details: dict[str, Any] = {"r": r, "ci_low": lo, "ci_high": hi, "p": p, "n": n, "kind": kd}
    word_en, word_id = _strength(r)
    when_en = "measured at the same time" if kd == "concurrent" else "measured later"
    when_id = "diukur pada waktu yang sama" if kd == "concurrent" else "diukur kemudian"
    extra_en = extra_id = ""
    if ctrl:
        import statsmodels.api as sm

        y = frame["__crit"].to_numpy(dtype=float)
        x0 = sm.add_constant(frame[ctrl].to_numpy(dtype=float), has_constant="add")
        x1 = np.column_stack([x0, frame["__score"].to_numpy(dtype=float)])
        m0 = sm.OLS(y, x0).fit()
        m1 = sm.OLS(y, x1).fit()
        f_val, p_inc, _ = m1.compare_f_test(m0)
        d_r2 = float(m1.rsquared - m0.rsquared)
        details.update({"delta_r2": d_r2, "f": float(f_val), "p_incremental": float(p_inc), "controls": ctrl})
        if p_inc < a:
            extra_en = f" Beyond {', '.join(ctrl)} it adds {d_r2:.3f} to R-squared (F = {f_val:.2f}, p = {p_inc:.3f})."
            extra_id = f" Di luar {', '.join(ctrl)}, skala ini menambah R-squared {d_r2:.3f} (F = {f_val:.2f}, p = {p_inc:.3f})."
        else:
            extra_en = f" It adds little beyond {', '.join(ctrl)} (R-squared +{d_r2:.3f}, p = {p_inc:.3f})."
            extra_id = (
                f" Tambahannya kecil di luar {', '.join(ctrl)} (R-squared +{d_r2:.3f}, p = {p_inc:.3f})."
            )
    shown = (
        f"r = {r:.2f}, {round(level * 100)}% CI [{lo:.2f}, {hi:.2f}], p = {p:.3f}"
        if p >= 0.001
        else (f"r = {r:.2f}, {round(level * 100)}% CI [{lo:.2f}, {hi:.2f}], p < 0.001")
    )
    good = p < a and r > 0 and abs(r) >= 0.3
    if good:
        outcome, problem = "supported", False
        verdict = M(
            "The scale shows {w} {kind} validity: {s}.{x}",
            "Skala menunjukkan validitas {kind_id} yang {w_id}: {s}.{x_id}",
            w=word_en,
            w_id=word_id,
            kind=kd,
            kind_id="konkuren" if kd == "concurrent" else "prediktif",
            s=shown,
            x=extra_en,
            x_id=extra_id,
        )
        meaning = M(
            "People who score higher on the scale also score higher on the criterion ({when}), as they should.",
            "Responden dengan skor skala lebih tinggi juga punya skor kriteria lebih tinggi ({when_id}), sesuai "
            "harapan.",
            when=when_en,
            when_id=when_id,
        )
        nxt = M(
            "Report r with its interval as evidence of criterion validity.",
            "Laporkan r beserta intervalnya sebagai bukti validitas kriteria.",
        )
    elif p < a and r > 0:
        outcome, problem = "weak", None
        verdict = M(
            "The link with the criterion is real but weak: {s}.{x}",
            "Hubungan dengan kriteria nyata tetapi lemah: {s}.{x_id}",
            s=shown,
            x=extra_en,
            x_id=extra_id,
        )
        meaning = M(
            "The scale moves with the criterion, but much of the criterion is left unexplained.",
            "Skala bergerak searah kriteria, tetapi sebagian besar kriteria belum terjelaskan.",
        )
        nxt = M(
            "Report it as limited support; check whether the criterion is measured reliably.",
            "Laporkan sebagai dukungan terbatas; periksa apakah kriteria diukur dengan reliabel.",
        )
    else:
        outcome, problem = "not_supported", True
        verdict = M(
            "The scale does not go with the criterion as expected: {s}.{x}",
            "Skala tidak berhubungan dengan kriteria seperti yang diharapkan: {s}.{x_id}",
            s=shown,
            x=extra_en,
            x_id=extra_id,
        )
        meaning = M(
            "There is no clear positive link, so this criterion gives no evidence that the scale measures what it "
            "should.",
            "Tidak ada hubungan positif yang jelas, jadi kriteria ini tidak memberi bukti bahwa skala mengukur yang "
            "seharusnya.",
        )
        nxt = M(
            "Check the direction of the coding (reverse items) and whether this criterion really should follow from "
            "the scale. If it should, revisit the items.",
            "Periksa arah pengodean (item terbalik) dan apakah kriteria ini memang seharusnya mengikuti skala. Jika "
            "ya, tinjau ulang item-itemnya.",
        )
    return make_result(
        key="criterion_validity",
        name=M("Criterion validity", "Validitas kriteria"),
        checks=M(
            "How strongly the scale score correlates with an outside criterion; r of 0.30 or more and significant is "
            "usual support, 0.50 or more is strong.",
            "Seberapa kuat skor skala berkorelasi dengan kriteria luar; r 0,30 atau lebih dan signifikan adalah "
            "dukungan yang biasa, 0,50 atau lebih kuat.",
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        statistic=r,
        p_value=p,
        alpha=a,
        problem=problem,
        statistic_name="r",
        outcome=outcome,
        details=details,
    )


# ---------------------------------------------------------------------------------------------------
# Nomological validity
# ---------------------------------------------------------------------------------------------------


def _expected(expected: Any) -> list[tuple[str, str, str]]:
    out: list[tuple[str, str, str]] = []
    pairs: list[Any]
    if isinstance(expected, Mapping):
        pairs = [(k[0], k[1], v) for k, v in expected.items()]
    elif isinstance(expected, Sequence) and not isinstance(expected, str):
        pairs = list(expected)
    else:
        raise TypeError("expected must be a dict {('A', 'B'): '+'} or a list of ('A', 'B', '+') triples.")
    for p in pairs:
        if not isinstance(p, Sequence) or isinstance(p, str) or len(p) != 3:
            raise TypeError(f"Each expected relation needs two construct names and a sign, not {p!r}.")
        a, b, sign = str(p[0]), str(p[1]), str(p[2]).strip().lower()
        if sign in ("+", "positive", "pos", "positif"):
            sign = "+"
        elif sign in ("-", "negative", "neg", "negatif"):
            sign = "-"
        else:
            raise ValueError(f"The sign for {a} and {b} must be '+' or '-', not {p[2]!r}.")
        out.append((a, b, sign))
    if not out:
        raise ValueError("expected needs at least one relation.")
    return out


def nomological_validity(
    data: pd.DataFrame,
    constructs: Mapping[str, str | Sequence[str]],
    expected: Any,
    *,
    alpha: float = 0.05,
    adjust: str = "holm",
) -> MsgResult:
    """Nomological validity: do the constructs relate the way theory says they should?

    Parameters
    ----------
    data : DataFrame
        One row per respondent.
    constructs : dict
        Construct name -> one column or a list of item columns (averaged).
    expected : dict or list
        The relations theory predicts: ``{("Trust", "Loyalty"): "+",
        ("Price", "Loyalty"): "-"}`` or ``[("Trust", "Loyalty", "+")]``.
    alpha : float, default 0.05
        Significance level.
    adjust : {"holm", "bonferroni", "none"}, default "holm"
        Correction of the p-values for testing several relations.

    Returns
    -------
    MsgResult
        ``details["relations"]`` has r, p, adjusted p, the expected sign and
        whether each relation is supported (right sign and significant).
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame with one row per respondent.")
    a = _check_alpha(alpha)
    adj = str(adjust).lower()
    if adj not in ("holm", "bonferroni", "none"):
        raise ValueError(f"adjust must be 'holm', 'bonferroni' or 'none', not {adjust!r}.")
    if not isinstance(constructs, Mapping) or not constructs:
        raise TypeError("constructs must be a dict: construct name -> column or list of item columns.")
    rel = _expected(expected)
    unknown = sorted({c for x, y, _ in rel for c in (x, y)} - set(map(str, constructs)))
    if unknown:
        raise KeyError(
            f"These constructs are used in expected but not defined in constructs: {', '.join(unknown)}."
        )
    scores = pd.DataFrame({str(k): _score(data, v, f"construct {k}") for k, v in constructs.items()})
    rows = []
    for x, y, sign in rel:
        pair = scores[[x, y]].dropna()
        if len(pair) < 4:
            raise ValueError(f"Too few complete rows for {x} and {y}.")
        res = stats.pearsonr(pair[x], pair[y])
        rows.append(
            {
                "from": x,
                "to": y,
                "expected": sign,
                "r": float(res.statistic),
                "p": float(res.pvalue),
                "n": len(pair),
            }
        )
    table = pd.DataFrame(rows)
    if adj == "none":
        table["p_adjusted"] = table["p"]
    else:
        from statsmodels.stats.multitest import multipletests

        table["p_adjusted"] = multipletests(table["p"].to_numpy(), method=adj)[1]
    right = np.where(table["expected"] == "+", table["r"] > 0, table["r"] < 0)
    table["supported"] = right & (table["p_adjusted"] < a)
    k = int(table["supported"].sum())
    total = len(table)
    failed = [f"{r['from']}-{r['to']}" for _, r in table.iterrows() if not r["supported"]]
    if k == total:
        outcome, problem = "supported", False
        verdict = M(
            "All {t} relations predicted by theory are found, in the expected direction.",
            "Semua {t} hubungan yang diprediksi teori ditemukan, dengan arah yang diharapkan.",
            t=str(total),
        )
        meaning = M(
            "The scale behaves like the idea it should measure, which supports its nomological validity.",
            "Skala berperilaku seperti konsep yang hendak diukurnya, sehingga mendukung validitas nomologisnya.",
        )
        nxt = M(
            "Report the correlation table with the expected signs. In a structural model, the same check is the "
            "significance of the paths (pm.pls_sem or pm.sem).",
            "Laporkan tabel korelasi dengan tanda yang diharapkan. Dalam model struktural, cek yang sama adalah "
            "signifikansi jalur (pm.pls_sem atau pm.sem).",
        )
    elif k >= total / 2:
        outcome, problem = "partly", None
        verdict = M(
            "{k} of {t} predicted relations are found; not found: {list}.",
            "{k} dari {t} hubungan yang diprediksi ditemukan; tidak ditemukan: {list}.",
            k=str(k),
            t=str(total),
            list=", ".join(failed),
        )
        meaning = M(
            "The scale mostly behaves as theory says, with some exceptions.",
            "Skala sebagian besar berperilaku sesuai teori, dengan beberapa pengecualian.",
        )
        nxt = M(
            "Discuss the missing relations: small samples, a weak measure of the other construct, or theory that "
            "does not hold in your setting.",
            "Bahas hubungan yang tidak muncul: sampel kecil, ukuran konstruk lain yang lemah, atau teori yang tidak "
            "berlaku di konteks Anda.",
        )
    else:
        outcome, problem = "not_supported", True
        verdict = M(
            "Only {k} of {t} predicted relations are found; not found: {list}.",
            "Hanya {k} dari {t} hubungan yang diprediksi ditemukan; tidak ditemukan: {list}.",
            k=str(k),
            t=str(total),
            list=", ".join(failed),
        )
        meaning = M(
            "The scale does not relate to other constructs the way theory predicts, so its meaning is in doubt.",
            "Skala tidak berhubungan dengan konstruk lain seperti prediksi teori, jadi maknanya diragukan.",
        )
        nxt = M(
            "Check reverse-coded items and the reliability of each scale (pm.reliability), then revisit the items "
            "or the theory.",
            "Periksa item yang dibalik kodenya dan reliabilitas tiap skala (pm.reliability), lalu tinjau ulang item "
            "atau teorinya.",
        )
    return make_result(
        key="nomological_validity",
        name=M("Nomological validity", "Validitas nomologis"),
        checks=M(
            "Whether each relation theory predicts has the expected sign and is significant after a {adj} correction "
            "(Cronbach & Meehl, 1955).",
            "Apakah setiap hubungan yang diprediksi teori punya tanda yang diharapkan dan signifikan setelah koreksi "
            "{adj} (Cronbach & Meehl, 1955).",
            adj=adj,
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        statistic=k / total,
        problem=problem,
        statistic_name="share supported",
        outcome=outcome,
        details={"relations": table, "supported": k, "total": total, "adjust": adj},
    )
