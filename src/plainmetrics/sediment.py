"""Sedimentology, stratigraphy and palaeontology statistics (added in 0.5.0).

- :func:`grain_size`: Folk & Ward (1957) graphic mean, sorting, skewness and
  kurtosis with their verbal classes, moment statistics (Friedman & Johnson, 1982)
  and the cumulative curve, from sieve or laser results;
- :func:`markov_facies`: facies transition counts and probabilities and a chi-square
  test of whether the order of beds is random (Davis, 2002, §4.3), including
  embedded chains with no self-transitions (quasi-independence, Goodman, 1968);
- :func:`diversity`: richness, Shannon, Simpson, evenness and rarefaction of fossil
  or species counts.

Runs tests use ``pm.runs_test``. Folk-Ward statistics reproduce the exact values
for a normal distribution in phi; the Markov chi-square matches R's ``loglin``;
diversity indices and rarefaction match ``vegan``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import special, stats

from ._field_core import (
    FieldReport,
    Section,
    choice,
    fmt,
    line,
    make_report,
    numbers,
    problem,
    same_length,
)
from ._result import p_phrase

__all__ = ["diversity", "grain_size", "markov_facies"]


def _folk_words(sorting: float, skew: float, kurt: float, mean: float) -> dict[str, tuple[str, str]]:
    def pick(v: float, table: list[tuple[float, str, str]]) -> tuple[str, str]:
        for upper, en, idn in table:
            if v < upper:
                return en, idn
        return table[-1][1], table[-1][2]

    return {
        "sorting": pick(
            sorting,
            [
                (0.35, "very well sorted", "terpilah sangat baik"),
                (0.50, "well sorted", "terpilah baik"),
                (0.71, "moderately well sorted", "terpilah agak baik"),
                (1.00, "moderately sorted", "terpilah sedang"),
                (2.00, "poorly sorted", "terpilah buruk"),
                (4.00, "very poorly sorted", "terpilah sangat buruk"),
                (np.inf, "extremely poorly sorted", "terpilah amat sangat buruk"),
            ],
        ),
        "skewness": pick(
            skew,
            [
                (-0.3, "very coarse skewed", "menceng sangat kasar"),
                (-0.1, "coarse skewed", "menceng kasar"),
                (0.1, "symmetrical", "simetris"),
                (0.3, "fine skewed", "menceng halus"),
                (np.inf, "very fine skewed", "menceng sangat halus"),
            ],
        ),
        "kurtosis": pick(
            kurt,
            [
                (0.67, "very platykurtic", "sangat platikurtik"),
                (0.90, "platykurtic", "platikurtik"),
                (1.11, "mesokurtic", "mesokurtik"),
                (1.50, "leptokurtic", "leptokurtik"),
                (3.00, "very leptokurtic", "sangat leptokurtik"),
                (np.inf, "extremely leptokurtic", "amat sangat leptokurtik"),
            ],
        ),
        "size": pick(
            mean,
            [
                (-1, "gravel", "kerikil"),
                (0, "very coarse sand", "pasir sangat kasar"),
                (1, "coarse sand", "pasir kasar"),
                (2, "medium sand", "pasir sedang"),
                (3, "fine sand", "pasir halus"),
                (4, "very fine sand", "pasir sangat halus"),
                (8, "silt", "lanau"),
                (np.inf, "clay", "lempung"),
            ],
        ),
    }


def grain_size(sizes: Any, weights: Any, unit: str = "mm") -> FieldReport:
    """Grain-size statistics from sieve (or laser) results.

    Parameters
    ----------
    sizes : array-like
        Sieve opening (the size *retained on*) for each fraction, or the class
        lower edge, in mm (default), micrometres ("um") or phi ("phi").
    weights : array-like
        Weight (or volume %) retained in each fraction.
    unit : {"mm", "um", "phi"}

    Returns
    -------
    FieldReport
        ``.values``: Folk & Ward ``mean``, ``sorting``, ``skewness``, ``kurtosis``
        (phi units), percentiles ``phi5`` ... ``phi95``, ``median_mm``, and
        moment statistics ``moment_mean``, ``moment_sd``, ``moment_skewness``,
        ``moment_kurtosis``; verbal classes in the sentences.
    """
    unit = choice(unit, ("mm", "um", "phi"), "unit")
    s = numbers(sizes, "sizes", drop_missing=False)
    w = numbers(weights, "weights", nonnegative=True, drop_missing=False)
    same_length(sizes=s, weights=w)
    if unit != "phi" and np.any(s <= 0):
        raise problem(
            "Sizes in mm or micrometres must be above 0.", "Ukuran dalam mm atau mikrometer harus di atas 0."
        )
    phi = s if unit == "phi" else -np.log2(s / (1000.0 if unit == "um" else 1.0))
    if w.sum() <= 0 or s.size < 3:
        raise problem(
            "Need at least 3 fractions with some weight.", "Perlu paling sedikit 3 fraksi dengan berat."
        )
    order = np.argsort(phi)  # coarse (small phi) to fine
    phi, w = phi[order], w[order]
    pct = 100 * w / w.sum()
    # Sieve convention: the weight retained on sieve phi_i lies between the next coarser sieve and
    # phi_i, so the cumulative percent coarser than phi_i includes it. The coarsest class is taken
    # to be as wide as the next one.
    lower = np.concatenate([[phi[0] - (phi[1] - phi[0])], phi[:-1]])
    cum = np.cumsum(pct)
    xs = np.concatenate([[lower[0]], phi])
    ys = np.concatenate([[0.0], cum])

    def q(p: float) -> float:
        return float(np.interp(p, ys, xs))

    p5, p16, p25, p50, p75, p84, p95 = (q(v) for v in (5, 16, 25, 50, 75, 84, 95))
    mean = (p16 + p50 + p84) / 3
    sorting = (p84 - p16) / 4 + (p95 - p5) / 6.6
    skew = (p16 + p84 - 2 * p50) / (2 * (p84 - p16)) + (p5 + p95 - 2 * p50) / (2 * (p95 - p5))
    kurt = (p95 - p5) / (2.44 * (p75 - p25))
    mid = (lower + phi) / 2
    f = pct / 100
    m1 = float(np.sum(f * mid))
    m2 = float(np.sqrt(np.sum(f * (mid - m1) ** 2)))
    m3 = float(np.sum(f * (mid - m1) ** 3) / m2**3)
    m4 = float(np.sum(f * (mid - m1) ** 4) / m2**4)
    words = _folk_words(sorting, skew, kurt, mean)
    cumtab = pd.DataFrame({"phi": phi, "mm": 2.0 ** (-phi), "percent": pct, "cumulative_percent": cum})
    values = {
        "mean": mean,
        "sorting": sorting,
        "skewness": skew,
        "kurtosis": kurt,
        "median_phi": p50,
        "median_mm": float(2.0 ** (-p50)),
        "mean_mm": float(2.0 ** (-mean)),
        "phi5": p5,
        "phi16": p16,
        "phi25": p25,
        "phi50": p50,
        "phi75": p75,
        "phi84": p84,
        "phi95": p95,
        "moment_mean": m1,
        "moment_sd": m2,
        "moment_skewness": m3,
        "moment_kurtosis": m4,
    }

    def draw(ax: Any, **_: Any) -> None:
        ax.plot(xs, ys, "o-")
        ax.set_xlabel("Grain size (phi; larger = finer)")
        ax.set_ylabel("Cumulative percent coarser")
        ax.axhline(50, color="grey", ls=":")

    lines = [
        line(
            "Graphic mean = {m} phi ({mm} mm): {size_en}; sorting = {s} phi: {sort_en}.",
            "Rata-rata grafis = {m} phi ({mm} mm): {size_id}; pemilahan = {s} phi: {sort_id}.",
            m=fmt(mean, 2),
            mm=fmt(2.0 ** (-mean)),
            size_en=words["size"][0],
            size_id=words["size"][1],
            s=fmt(sorting, 2),
            sort_en=words["sorting"][0],
            sort_id=words["sorting"][1],
        ),
        line(
            "Skewness = {sk} ({sk_en}); kurtosis = {k} ({k_en}).",
            "Kemencengan = {sk} ({sk_id}); kurtosis = {k} ({k_id}).",
            sk=fmt(skew, 2),
            sk_en=words["skewness"][0],
            sk_id=words["skewness"][1],
            k=fmt(kurt, 2),
            k_en=words["kurtosis"][0],
            k_id=words["kurtosis"][1],
        ),
        line(
            "Folk & Ward values come from the cumulative curve (.plot()); moment values from class midpoints. Report the method you used.",
            "Nilai Folk & Ward berasal dari kurva kumulatif (.plot()); nilai momen dari titik tengah kelas. Laporkan metode yang dipakai.",
        ),
    ]
    return make_report(
        ("Grain-size statistics (Folk & Ward)", "Statistik ukuran butir (Folk & Ward)"),
        (
            "Describes a sediment's typical grain size, how uniform the grains are, and the shape of the size distribution.",
            "Menggambarkan ukuran butir khas sedimen, keseragaman butir, dan bentuk sebaran ukuran.",
        ),
        [Section(("Result", "Hasil"), lines, cumtab)],
        values=values,
        tables={"cumulative": cumtab},
        plotter=draw,
    )


def _quasi_independence(counts: np.ndarray, max_iter: int = 10000) -> np.ndarray:
    """Expected counts with structural zeros on the diagonal (iterative proportional fitting)."""
    m = counts.shape[0]
    e = np.ones_like(counts, dtype=float) - np.eye(m)
    rows, cols = counts.sum(axis=1), counts.sum(axis=0)
    for _ in range(max_iter):
        e *= (rows / np.maximum(e.sum(axis=1), 1e-300))[:, None]
        e *= (cols / np.maximum(e.sum(axis=0), 1e-300))[None, :]
        if np.allclose(e.sum(axis=1), rows, rtol=1e-15, atol=1e-13) and np.allclose(
            e.sum(axis=0), cols, rtol=1e-15, atol=1e-13
        ):
            break
    return np.asarray(e)


def markov_facies(sequence: Sequence[Any], embedded: bool | None = None, alpha: float = 0.05) -> FieldReport:
    """Markov chain analysis of a vertical facies succession: is the order of beds random?

    Parameters
    ----------
    sequence : list
        Facies codes from bottom to top, for example ["sand", "silt", "shale", ...].
    embedded : bool, optional
        True when repeated facies were merged (no self-transitions are possible);
        then the expected counts use quasi-independence (structural zeros on the
        diagonal). Default: True if the sequence never repeats a facies.
    alpha : float, default 0.05

    Returns
    -------
    FieldReport
        ``.tables["counts"]``, ``.tables["probabilities"]`` (row = from, column =
        to), ``.tables["expected"]``, ``.tables["difference"]`` (observed minus
        expected probabilities: positive = preferred transition) and
        ``.values``: ``chi2``, ``df``, ``p_value``.
    """
    from ._compat import check_alpha

    alpha = check_alpha(alpha)
    seq = [s for s in sequence if s is not None and not (isinstance(s, float) and np.isnan(s))]
    if len(seq) < 5:
        raise problem("Need a sequence of at least 5 beds.", "Perlu urutan paling sedikit 5 lapisan.")
    states = sorted(set(map(str, seq)))
    m = len(states)
    if m < 2:
        raise problem("Need at least 2 different facies.", "Perlu paling sedikit 2 fasies berbeda.")
    idx = {s: i for i, s in enumerate(states)}
    codes = [idx[str(s)] for s in seq]
    counts = np.zeros((m, m))
    for a, b in zip(codes[:-1], codes[1:], strict=True):
        counts[a, b] += 1
    if embedded is None:
        embedded = bool(np.trace(counts) == 0)
    if embedded and np.trace(counts) > 0:
        raise problem(
            "embedded=True but some facies follow themselves; merge repeated beds first or use embedded=False.",
            "embedded=True tetapi ada fasies yang mengikuti dirinya sendiri; gabungkan lapisan berulang dulu atau pakai embedded=False.",
        )
    if embedded:
        if m < 3:
            raise problem(
                "An embedded chain needs at least 3 facies.",
                "Rantai tertanam memerlukan paling sedikit 3 fasies.",
            )
        exp = _quasi_independence(counts)
        df = (m - 1) ** 2 - m
    else:
        exp = np.outer(counts.sum(axis=1), counts.sum(axis=0)) / counts.sum()
        df = (m - 1) ** 2
    mask = exp > 0
    chi2 = float(np.sum((counts[mask] - exp[mask]) ** 2 / exp[mask]))
    g2 = float(
        2
        * np.sum(counts[mask & (counts > 0)] * np.log(counts[mask & (counts > 0)] / exp[mask & (counts > 0)]))
    )
    p = float(stats.chi2.sf(chi2, df)) if df > 0 else float("nan")
    with np.errstate(invalid="ignore", divide="ignore"):
        prob = np.nan_to_num(counts / counts.sum(axis=1, keepdims=True))
        eprob = np.nan_to_num(exp / exp.sum(axis=1, keepdims=True))

    def frame(a: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(a, index=states, columns=states)

    diff = prob - eprob
    i, j = np.unravel_index(np.argmax(diff), diff.shape)
    small = bool(np.mean(exp[mask] < 5) > 0.2)
    random = p >= alpha
    lines = [
        line(
            "{n} beds, {m} facies, {t} transitions ({kind_en} chain).",
            "{n} lapisan, {m} fasies, {t} transisi (rantai {kind_id}).",
            n=len(seq),
            m=m,
            t=int(counts.sum()),
            kind_en="embedded" if embedded else "ordinary",
            kind_id="tertanam" if embedded else "biasa",
        ),
        line(
            "Chi-square = {c} on {df} degrees of freedom, {p}: {v_en}.",
            "Chi-kuadrat = {c} dengan derajat bebas {df}, {p}: {v_id}.",
            c=fmt(chi2),
            df=df,
            p=p_phrase(p),
            v_en="the order looks random"
            if random
            else "the beds follow a preferred order (a cyclic or Markov pattern)",
            v_id="urutannya tampak acak"
            if random
            else "lapisan mengikuti urutan tertentu (pola siklus atau Markov)",
        ),
        line(
            "Most preferred transition: {a} -> {b} ({o} observed vs {e} expected probability).",
            "Transisi paling disukai: {a} -> {b} (peluang teramati {o} vs harapan {e}).",
            a=states[i],
            b=states[j],
            o=fmt(float(prob[i, j]), 2),
            e=fmt(float(eprob[i, j]), 2),
        ),
    ]
    if small:
        lines.append(
            line(
                "Many expected counts are below 5, so the p-value is rough; a longer section would help.",
                "Banyak hitungan harapan di bawah 5, sehingga nilai p kasar; penampang yang lebih panjang akan membantu.",
            )
        )
    return make_report(
        ("Markov chain analysis of facies", "Analisis rantai Markov fasies"),
        (
            "Counts which facies follow which, and tests whether the order of beds is more regular than chance.",
            "Menghitung fasies mana mengikuti fasies mana, dan menguji apakah urutan lapisan lebih teratur daripada kebetulan.",
        ),
        [Section(("Transitions", "Transisi"), lines, frame(prob))],
        values={"chi2": chi2, "g2": g2, "df": df, "p_value": p, "embedded": embedded},
        tables={
            "counts": frame(counts),
            "probabilities": frame(prob),
            "expected": frame(exp),
            "difference": frame(diff),
        },
    )


def _rarefy(counts: np.ndarray, size: int) -> tuple[float, float]:
    """Expected species in a subsample of ``size`` (Hurlbert 1971) and its standard error (Heck et al. 1975)."""
    n = int(counts.sum())
    lc = special.gammaln
    p = np.exp(lc(n - counts + 1) + lc(n - size + 1) - lc(n - counts - size + 1) - lc(n + 1))
    p = np.where(n - counts >= size, p, 0.0)
    expected = float(np.sum(1 - p))
    var = float(np.sum(p * (1 - p)))
    s = counts.size
    for i in range(s):
        for j in range(i + 1, s):
            nij = n - counts[i] - counts[j]
            pij = (
                np.exp(lc(nij + 1) + lc(n - size + 1) - lc(nij - size + 1) - lc(n + 1))
                if nij >= size
                else 0.0
            )
            var += 2 * (pij - p[i] * p[j])
    return expected, float(np.sqrt(max(var, 0.0)))


def diversity(counts: Any, names: Sequence[str] | None = None, rarefy_to: int | None = None) -> FieldReport:
    """Diversity of one sample of fossil, pollen or species counts.

    Parameters
    ----------
    counts : array-like or dict
        Count of individuals of each species (or taxon).
    names : list of str, optional
    rarefy_to : int, optional
        Expected number of species in a subsample of this many individuals, to
        compare samples of different size fairly. Default: the smaller of 100 and
        the sample size.

    Returns
    -------
    FieldReport
        ``.values``: ``richness``, ``shannon`` (H', natural log), ``simpson``
        (1 - sum p^2, Gini-Simpson), ``inverse_simpson``, ``evenness`` (Pielou J),
        ``fisher_alpha`` and ``rarefied`` with its ``rarefied_se``, as R's
        ``vegan::diversity``, ``fisher.alpha`` and ``rarefy``.
    """
    if isinstance(counts, dict):
        names = list(counts)
        counts = list(counts.values())
    c = numbers(counts, "counts", nonnegative=True, drop_missing=False)
    if np.any(c != np.round(c)):
        raise problem(
            "Counts must be whole numbers of individuals.", "Hitungan harus bilangan bulat individu."
        )
    labels = list(names) if names is not None else [f"sp{i + 1}" for i in range(c.size)]
    if len(labels) != c.size:
        raise problem("names must have one name per count.", "names harus berisi satu nama per hitungan.")
    labels = [nm for nm, v in zip(labels, c, strict=True) if v > 0]
    c = c[c > 0]
    if c.size < 1:
        raise problem("No species were counted.", "Tidak ada spesies yang dihitung.")
    n = int(c.sum())
    p = c / n
    s = c.size
    shannon = float(-np.sum(p * np.log(p)))
    simpson = float(1 - np.sum(p**2))
    inv = float(1 / np.sum(p**2))
    even = shannon / np.log(s) if s > 1 else float("nan")
    from scipy import optimize

    if s < n:
        alpha_f = float(optimize.brentq(lambda a: a * np.log(1 + n / a) - s, 1e-8, 1e8))
    else:
        alpha_f = float("inf")
    size = min(100, n) if rarefy_to is None else int(rarefy_to)
    if not 1 <= size <= n:
        raise problem(f"rarefy_to must be between 1 and {n}.", f"rarefy_to harus antara 1 dan {n}.")
    rare, rare_se = _rarefy(c, size)
    lines = [
        line(
            "{s} species among {n} individuals. Shannon H' = {h}; Simpson (1 - D) = {d}; evenness J = {j}.",
            "{s} spesies di antara {n} individu. Shannon H' = {h}; Simpson (1 - D) = {d}; kemerataan J = {j}.",
            s=s,
            n=n,
            h=fmt(shannon),
            d=fmt(simpson),
            j=fmt(even),
        ),
        line(
            "In a sample of {k} individuals you would expect {r} species (se {se}); use this to compare samples of different size.",
            "Dalam sampel {k} individu Anda akan mengharapkan {r} spesies (se {se}); pakai ini untuk membandingkan sampel berbeda ukuran.",
            k=size,
            r=fmt(rare, 1),
            se=fmt(rare_se, 2),
        ),
    ]
    return make_report(
        ("Diversity indices", "Indeks keanekaragaman"),
        (
            "Measures how many species a sample holds and how evenly the individuals are shared among them.",
            "Mengukur berapa banyak spesies dalam sampel dan seberapa merata individu terbagi di antaranya.",
        ),
        [Section(("Result", "Hasil"), lines)],
        values={
            "richness": s,
            "individuals": n,
            "shannon": shannon,
            "simpson": simpson,
            "inverse_simpson": inv,
            "evenness": float(even),
            "fisher_alpha": alpha_f,
            "rarefied": rare,
            "rarefied_se": rare_se,
        },
        tables={"species": pd.DataFrame({"species": labels, "count": c, "share": p})},
    )
