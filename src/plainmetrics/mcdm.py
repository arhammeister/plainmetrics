"""Multi-criteria decision making: AHP, fuzzy AHP, TOPSIS, SAW and weight sensitivity (added in 0.5.0).

Use these tools to choose between options (suppliers, sites, machines,
projects) when several criteria matter at once.

- :func:`ahp` - Analytic Hierarchy Process: weights from pairwise comparisons,
  with the consistency ratio; optional scores of options under each criterion.
- :func:`ahp_group` - combine several people's comparison matrices (geometric mean).
- :func:`fuzzy_ahp` - Buckley's fuzzy AHP for uncertain judgments.
- :func:`topsis` - rank options by closeness to the ideal option.
- :func:`saw` - simple additive weighting (weighted sum of normalised scores).
- :func:`weight_sensitivity` - how far a criterion weight can move before the best option changes.

References: Saaty, *The Analytic Hierarchy Process* (1980), random indices
from Saaty (1980); Aczel & Saaty (1983) for group judgments; Buckley (1985)
for fuzzy AHP; Hwang & Yoon, *Multiple Attribute Decision Making* (1981) for
TOPSIS and SAW.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ._bilingual import add_labels
from ._msgresult import M
from ._ops_core import OpsReport, Section, check_choice, fmt, labels, ops_check, ops_report
from ._result import Result

__all__ = ["ahp", "ahp_group", "fuzzy_ahp", "topsis", "saw", "weight_sensitivity", "RANDOM_INDEX"]

add_labels({"consistency ratio": "rasio konsistensi"})

#: Saaty's (1980) random consistency index for matrices of size 1 to 15.
RANDOM_INDEX = {
    1: 0.0,
    2: 0.0,
    3: 0.58,
    4: 0.90,
    5: 1.12,
    6: 1.24,
    7: 1.32,
    8: 1.41,
    9: 1.45,
    10: 1.49,
    11: 1.51,
    12: 1.48,
    13: 1.56,
    14: 1.57,
    15: 1.59,
}


def _pairwise(matrix: Any, names: Sequence[Any] | None) -> tuple[np.ndarray, list[str]]:
    """A full reciprocal matrix from a square table, or from {(a, b): value} judgments."""
    if isinstance(matrix, Mapping):
        items: list[str] = []
        for a, b in matrix:
            for x in (str(a), str(b)):
                if x not in items:
                    items.append(x)
        if names is not None:
            items = [str(n) for n in names]
        n = len(items)
        A = np.ones((n, n))
        pos = {x: i for i, x in enumerate(items)}
        for (a, b), v in matrix.items():
            if str(a) not in pos or str(b) not in pos:
                raise ValueError(f"{a!r} or {b!r} is not in names.")
            val = float(v)
            if not val > 0:
                raise ValueError("Every comparison must be a positive number (1 to 9, or 1/9 to 1).")
            i, j = pos[str(a)], pos[str(b)]
            A[i, j], A[j, i] = val, 1 / val
        missing = [
            (items[i], items[j])
            for i in range(n)
            for j in range(i + 1, n)
            if (items[i], items[j]) not in {(str(a), str(b)) for a, b in matrix}
            and (items[j], items[i]) not in {(str(a), str(b)) for a, b in matrix}
        ]
        if missing:
            raise ValueError(f"Missing comparisons, for example {missing[0]}. Compare every pair once.")
        return A, items
    if isinstance(matrix, pd.DataFrame):
        names = list(matrix.columns) if names is None else names
        matrix = matrix.to_numpy()
    A = np.asarray(matrix, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] < 2:
        raise ValueError("The comparison matrix must be square, at least 2 x 2.")
    if not np.all(A > 0) or not np.all(np.isfinite(A)):
        raise ValueError("Every entry of the comparison matrix must be a positive number.")
    if not np.allclose(np.diag(A), 1):
        raise ValueError("The diagonal of the comparison matrix must be 1 (each item compared with itself).")
    if not np.allclose(A * A.T, 1, rtol=1e-3):
        raise ValueError("The matrix must be reciprocal: if A is 3 times B, B must be 1/3 of A.")
    return A, labels(A.shape[0], names, "names")


def _eigen(A: np.ndarray) -> tuple[np.ndarray, float]:
    vals, vecs = np.linalg.eig(A)
    k = int(np.argmax(vals.real))
    w = np.abs(vecs[:, k].real)
    return w / w.sum(), float(vals[k].real)


def _consistency(lam: float, n: int) -> tuple[float, float | None]:
    ci = (lam - n) / (n - 1) if n > 1 else 0.0
    ri = RANDOM_INDEX.get(n)
    if ri is None:
        raise ValueError("AHP matrices can have at most 15 items (Saaty's random index stops there).")
    return ci, (ci / ri if ri > 0 else None)


def _cr_check(cr: float | None, name: str) -> Result:
    ok = cr is None or cr <= 0.10
    shown = 0.0 if cr is None else cr
    return ops_check(
        key="ahp_consistency",
        name=M("Are the comparisons for {n} consistent?", "Apakah perbandingan untuk {n} konsisten?", n=name),
        checks=M(
            "The consistency ratio (CR): 0.10 or less is acceptable (Saaty).",
            "Rasio konsistensi (CR): 0,10 atau kurang dapat diterima (Saaty).",
        ),
        verdict=M("Yes, CR = {cr}.", "Ya, CR = {cr}.", cr=fmt(shown, 3))
        if ok
        else M("No, CR = {cr} is above 0.10.", "Tidak, CR = {cr} di atas 0,10.", cr=fmt(shown, 3)),
        meaning=M(
            "The judgments agree with each other well enough to trust the weights.",
            "Penilaian cukup selaras satu sama lain sehingga bobot dapat dipercaya.",
        )
        if ok
        else M(
            "Some judgments contradict each other (for example A > B and B > C but C > A), so the weights are shaky.",
            "Sebagian penilaian saling bertentangan (misalnya A > B dan B > C tetapi C > A), sehingga bobot kurang dapat dipercaya.",
        ),
        next_step=M("Use the weights.", "Gunakan bobotnya.")
        if ok
        else M(
            "Revisit the comparisons with the biggest inconsistency (see the table 'inconsistency') and ask the judge again.",
            "Tinjau ulang perbandingan dengan ketidakkonsistenan terbesar (lihat tabel 'inconsistency') dan tanyakan lagi ke penilai.",
        ),
        statistic=shown,
        problem=not ok,
        statistic_name="consistency ratio",
        outcome="consistent" if ok else "inconsistent",
    )


def _weights_report(
    A: np.ndarray, names: list[str], method: str, title: str
) -> tuple[pd.Series, float, float | None, pd.DataFrame]:
    if method == "eigen":
        w, lam = _eigen(A)
    else:
        g = np.exp(np.log(A).mean(axis=1))
        w = g / g.sum()
        lam = float(np.mean((A @ w) / w))
    _, cr = _consistency(lam, len(names))
    eps = A * np.outer(1 / w, w)  # how far each judgment is from w_i / w_j
    bad = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            bad.append(
                {
                    "pair": f"{names[i]} vs {names[j]}",
                    "given": A[i, j],
                    "implied_by_weights": w[i] / w[j],
                    "ratio": max(eps[i, j], 1 / eps[i, j]),
                }
            )
    incons = pd.DataFrame(bad).sort_values("ratio", ascending=False).reset_index(drop=True)
    return pd.Series(w, index=names, name=title), lam, cr, incons


def ahp(
    criteria: Any,
    alternatives: Mapping[str, Any] | None = None,
    names: Sequence[Any] | None = None,
    method: str = "eigen",
) -> OpsReport:
    """Analytic Hierarchy Process (AHP) in one call.

    Parameters
    ----------
    criteria : square matrix, DataFrame or dict
        Pairwise comparisons of the criteria on Saaty's 1-9 scale (1 equal,
        3 moderately, 5 strongly, 7 very strongly, 9 extremely more important).
        A dict lists each pair once: ``{("cost", "quality"): 3, ...}`` means
        cost is moderately more important than quality.
    alternatives : dict, optional
        For each criterion, a comparison matrix (or dict) of the options under
        that criterion. Gives each option's overall score.
    names : list, optional
        Criterion names for a plain matrix.
    method : {"eigen", "geometric"}, default "eigen"
        Saaty's principal eigenvector or the row geometric mean.

    Returns
    -------
    OpsReport
        ``values`` has "weights" (dict), "lambda_max", "ci", "cr" and, with
        ``alternatives``, "scores" and "best". ``tables["inconsistency"]`` lists
        the comparisons that fit the weights worst.

    Notes
    -----
    CI = (lambda_max - n) / (n - 1), CR = CI / RI with Saaty's random index.
    Saaty's 3 x 3 example [[1, 3, 5], [1/3, 1, 3], [1/5, 1/3, 1]] gives weights
    0.637, 0.258, 0.105 and CR = 0.033.
    """
    how = check_choice(method, "method", ("eigen", "geometric"))
    A, crit = _pairwise(criteria, names)
    w, lam, cr, incons = _weights_report(A, crit, how, "weight")
    ci = (lam - len(crit)) / (len(crit) - 1)
    results: list[Result] = [_cr_check(cr, "the criteria")]
    lines = [
        M(
            "Criterion weights: {w}.",
            "Bobot kriteria: {w}.",
            w=", ".join(f"{k} {fmt(100 * v, 1)}%" for k, v in w.sort_values(ascending=False).items()),
        ),
        M(
            "lambda max = {l}, consistency index = {ci}, consistency ratio = {cr}.",
            "lambda maks = {l}, indeks konsistensi = {ci}, rasio konsistensi = {cr}.",
            l=fmt(lam, 4),
            ci=fmt(ci, 4),
            cr="n/a" if cr is None else fmt(cr, 4),
        ),
    ]
    tables: dict[str, pd.DataFrame] = {
        "weights": w.rename_axis("criterion").reset_index(),
        "inconsistency": incons,
    }
    sections = [
        Section(
            ("Criterion weights", "Bobot kriteria"),
            list(lines),
            table=tables["weights"],
            table_id_columns={"criterion": "kriteria", "weight": "bobot"},
            digits=4,
        )
    ]
    values: dict[str, Any] = {"weights": w.to_dict(), "lambda_max": lam, "ci": ci, "cr": cr}
    if alternatives is not None:
        missing = [c for c in crit if c not in alternatives]
        if missing:
            raise ValueError(f"No comparison of the options for criterion {missing[0]!r}.")
        local = {}
        opts: list[str] | None = None
        for c in crit:
            Ac, on = _pairwise(alternatives[c], opts)
            if opts is None:
                opts = on
            elif on != opts:
                raise ValueError("Every criterion must compare the same options in the same order.")
            wc, _, crc, _ = _weights_report(Ac, on, how, c)
            local[c] = wc
            results.append(_cr_check(crc, c))
        loc = pd.DataFrame(local)
        scores = (loc * w).sum(axis=1).sort_values(ascending=False)
        tab = loc.copy()
        tab["overall"] = scores
        tab = tab.sort_values("overall", ascending=False).rename_axis("option").reset_index()
        tables["scores"] = tab
        best = str(scores.index[0])
        sections.append(
            Section(
                ("Overall scores", "Skor keseluruhan"),
                [
                    M(
                        "Best option: {b} with an overall score of {s} (the runner-up has {r}).",
                        "Pilihan terbaik: {b} dengan skor keseluruhan {s} (urutan kedua {r}).",
                        b=best,
                        s=fmt(float(scores.iloc[0]), 3),
                        r=fmt(float(scores.iloc[1]), 3),
                    )
                ],
                table=tab,
                table_id_columns={"option": "pilihan", "overall": "keseluruhan"},
                digits=4,
            )
        )
        values.update({"scores": scores.to_dict(), "best": best})
    return ops_report(
        method=("Analytic Hierarchy Process (AHP)", "Analytic Hierarchy Process (AHP)"),
        about=(
            "Turns pairwise 'which matters more, and by how much?' judgments into weights, and checks they are consistent.",
            "Mengubah penilaian berpasangan 'mana yang lebih penting, dan seberapa?' menjadi bobot, lalu memeriksa konsistensinya.",
        ),
        sections=sections,
        values=values,
        tables=tables,
        results=results,
    )


def ahp_group(
    matrices: Sequence[Any], names: Sequence[Any] | None = None, method: str = "eigen"
) -> OpsReport:
    """Combine several judges' AHP comparison matrices by the element-wise geometric mean (Aczel & Saaty, 1983).

    Each matrix may be a square matrix, DataFrame or dict of pairs, all over
    the same items. The combined matrix is analysed with :func:`ahp`; each
    judge's own consistency ratio is listed in ``tables["judges"]``.
    """
    if len(matrices) < 2:
        raise ValueError("Give at least two judges' matrices.")
    mats = [_pairwise(m, names) for m in matrices]
    items = mats[0][1]
    if any(m[1] != items for m in mats):
        raise ValueError("Every judge must compare the same items in the same order.")
    G = np.exp(np.mean([np.log(m[0]) for m in mats], axis=0))
    rep = ahp(G, names=items, method=method)
    rows = []
    for k, (A, _) in enumerate(mats, start=1):
        _, lam_k, cr_k, _ = _weights_report(
            A, items, check_choice(method, "method", ("eigen", "geometric")), "w"
        )
        rows.append({"judge": k, "cr": cr_k, "consistent": cr_k is None or cr_k <= 0.10})
    judges = pd.DataFrame(rows)
    rep.tables["judges"] = judges
    rep.tables["combined_matrix"] = pd.DataFrame(G, index=items, columns=items)
    rep.method = ("Group AHP (geometric mean of judgments)", "AHP kelompok (rata-rata geometrik penilaian)")
    rep.sections.append(
        Section(
            ("Judges", "Penilai"),
            [
                M(
                    "{k} of {n} judges were consistent on their own (CR 0.10 or less).",
                    "{k} dari {n} penilai konsisten secara individu (CR 0,10 atau kurang).",
                    k=int(judges["consistent"].sum()),
                    n=len(judges),
                )
            ],
            table=judges,
            table_id_columns={"judge": "penilai", "consistent": "konsisten"},
            digits=3,
        )
    )
    return rep


def _tfn(v: Any) -> tuple[float, float, float]:
    if isinstance(v, (tuple, list)) and len(v) == 3:
        lo, mid, hi = (float(x) for x in v)
    else:
        m = float(v)
        if m <= 0:
            raise ValueError("Every judgment must be a positive number.")
        if m == 1:
            lo, mid, hi = 1.0, 1.0, 1.0
        elif m > 1:
            lo, mid, hi = max(1.0, m - 1), m, min(9.0, m + 1)
        else:
            k = 1 / m
            lo, mid, hi = 1 / min(9.0, k + 1), m, 1 / max(1.0, k - 1)
    if not 0 < lo <= mid <= hi:
        raise ValueError("A fuzzy judgment (low, middle, high) must have 0 < low <= middle <= high.")
    return lo, mid, hi


def fuzzy_ahp(matrix: Any, names: Sequence[Any] | None = None) -> OpsReport:
    """Fuzzy AHP by Buckley's (1985) geometric mean method.

    Parameters
    ----------
    matrix : square list of judgments
        Each judgment is a triangular fuzzy number ``(low, middle, high)`` or
        a crisp Saaty value, turned into ``(k - 1, k, k + 1)`` (bounded to 1-9)
        and its reciprocal.
    names : list, optional

    Notes
    -----
    Fuzzy geometric mean of each row r_i = (prod l)^(1/n), (prod m)^(1/n),
    (prod u)^(1/n); fuzzy weight w_i = r_i x (sum r)^-1 (with the bounds
    swapped); defuzzified by the centroid (l + m + u) / 3 and normalised.
    The consistency ratio is computed on the middle values.
    """
    if isinstance(matrix, pd.DataFrame):
        names = list(matrix.columns) if names is None else names
        matrix = matrix.to_numpy().tolist()
    rows = list(matrix)
    n = len(rows)
    if n < 2 or any(len(r) != n for r in rows):
        raise ValueError("The judgment matrix must be square, at least 2 x 2.")
    T = np.array([[_tfn(rows[i][j]) for j in range(n)] for i in range(n)])
    if not np.allclose(T[np.arange(n), np.arange(n)], 1):
        raise ValueError("The diagonal must be 1 (each item compared with itself).")
    nm = labels(n, names, "names")
    r = np.exp(np.log(T).mean(axis=1))  # n x 3
    tot = r.sum(axis=0)
    fw = np.column_stack([r[:, 0] / tot[2], r[:, 1] / tot[1], r[:, 2] / tot[0]])
    crisp = fw.mean(axis=1)
    w = crisp / crisp.sum()
    mid = T[:, :, 1]
    _, lam = _eigen(mid)
    _, cr = _consistency(lam, n)
    tab = pd.DataFrame({"criterion": nm, "low": fw[:, 0], "middle": fw[:, 1], "high": fw[:, 2], "weight": w})
    lines = [
        M(
            "Weights: {w}.",
            "Bobot: {w}.",
            w=", ".join(
                f"{a} {fmt(100 * b, 1)}%" for a, b in sorted(zip(nm, w, strict=True), key=lambda t: -t[1])
            ),
        )
    ]
    return ops_report(
        method=("Fuzzy AHP (Buckley)", "AHP fuzzy (Buckley)"),
        about=(
            "AHP for judgments given as ranges ('about 3, between 2 and 4') rather than exact numbers.",
            "AHP untuk penilaian berupa rentang ('sekitar 3, antara 2 dan 4') bukan angka pasti.",
        ),
        sections=[
            Section(
                ("Fuzzy weights", "Bobot fuzzy"),
                list(lines),
                table=tab,
                table_id_columns={
                    "criterion": "kriteria",
                    "low": "bawah",
                    "middle": "tengah",
                    "high": "atas",
                    "weight": "bobot",
                },
                digits=4,
            )
        ],
        values={"weights": dict(zip(nm, w.tolist(), strict=True)), "cr": cr},
        tables={"weights": tab},
        results=[_cr_check(cr, "the criteria")],
    )


# ---------------------------------------------------------------------------------------------
# TOPSIS and SAW
# ---------------------------------------------------------------------------------------------


def _decision(
    scores: Any, weights: Any, benefit: Any, options: Sequence[Any] | None, criteria: Sequence[Any] | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str]]:
    if isinstance(scores, pd.DataFrame):
        options = list(scores.index) if options is None else options
        criteria = list(scores.columns) if criteria is None else criteria
        X = scores.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    else:
        X = np.asarray(scores, dtype=float)
    if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 1:
        raise ValueError(
            "scores must be a table with one row per option (at least 2) and one column per criterion."
        )
    if not np.all(np.isfinite(X)):
        raise ValueError("scores has missing or non-numeric values.")
    m, n = X.shape
    opt = labels(m, options, "options")
    crit = labels(n, criteria, "criteria")
    if isinstance(weights, Mapping):
        weights = [weights[c] for c in crit]
    w = np.asarray(weights, dtype=float)
    if w.shape != (n,) or np.any(w < 0) or w.sum() == 0:
        raise ValueError(f"weights must be {n} non-negative numbers, one per criterion.")
    w = w / w.sum()
    if benefit is None:
        b = np.ones(n, dtype=bool)
    elif isinstance(benefit, Mapping):
        b = np.array([bool(benefit[c]) for c in crit])
    else:
        b = np.asarray(benefit, dtype=bool)
        if b.shape != (n,):
            raise ValueError(
                f"benefit must have {n} True/False values (True = higher is better, False = lower is better, like cost)."
            )
    return X, w, b, opt, crit


def topsis(
    scores: Any,
    weights: Any,
    benefit: Any = None,
    options: Sequence[Any] | None = None,
    criteria: Sequence[Any] | None = None,
) -> OpsReport:
    """TOPSIS: rank options by how close they are to the ideal option and how far from the worst.

    Parameters
    ----------
    scores : DataFrame or 2-D list
        One row per option, one column per criterion (raw values: prices, scores, days).
    weights : list or dict
        Importance of each criterion (from :func:`ahp`, or your own); they are
        scaled to sum to 1.
    benefit : list of bool or dict, optional
        True where higher is better, False where lower is better (cost, time,
        distance). By default every criterion is a benefit.

    Notes
    -----
    Vector normalisation r_ij = x_ij / sqrt(sum_i x_ij^2), weighted v = w r;
    ideal and anti-ideal per criterion; closeness C_i = d_i^- / (d_i^+ + d_i^-)
    (Hwang & Yoon, 1981).
    """
    X, w, b, opt, crit = _decision(scores, weights, benefit, options, criteria)
    norm = np.sqrt((X**2).sum(axis=0))
    if np.any(norm == 0):
        raise ValueError("A criterion has all values 0; remove it.")
    V = X / norm * w
    best = np.where(b, V.max(axis=0), V.min(axis=0))
    worst = np.where(b, V.min(axis=0), V.max(axis=0))
    dp = np.sqrt(((V - best) ** 2).sum(axis=1))
    dm = np.sqrt(((V - worst) ** 2).sum(axis=1))
    with np.errstate(invalid="ignore"):
        cc = np.where(dp + dm > 0, dm / (dp + dm), 0.5)
    return _ranking(
        ("TOPSIS", "TOPSIS"),
        (
            "Ranks options by distance to an imagined best option (best value on every criterion) and to the worst.",
            "Mengurutkan pilihan menurut jaraknya ke pilihan terbaik khayalan (nilai terbaik di setiap kriteria) dan ke yang terburuk.",
        ),
        opt,
        cc,
        {"d_best": dp, "d_worst": dm},
        w,
        crit,
        "closeness",
    )


def saw(
    scores: Any,
    weights: Any,
    benefit: Any = None,
    options: Sequence[Any] | None = None,
    criteria: Sequence[Any] | None = None,
) -> OpsReport:
    """Simple additive weighting (SAW): a weighted sum of normalised scores.

    Benefit criteria are scaled as x / max, cost criteria as min / x
    (Hwang & Yoon, 1981; MacCrimmon, 1968).
    """
    X, w, b, opt, crit = _decision(scores, weights, benefit, options, criteria)
    if np.any(X <= 0):
        raise ValueError("SAW needs all scores above 0 (it divides by them). Use pm.topsis() otherwise.")
    R = np.where(b, X / X.max(axis=0), X.min(axis=0) / X)
    total = R @ w
    return _ranking(
        ("Simple additive weighting (SAW)", "Simple additive weighting (SAW)"),
        (
            "Scales every criterion to 0-1 (1 = best) and adds them up with the weights.",
            "Menskalakan setiap kriteria ke 0-1 (1 = terbaik) lalu menjumlahkannya dengan bobot.",
        ),
        opt,
        total,
        {},
        w,
        crit,
        "score",
    )


def _ranking(
    method: tuple[str, str],
    about: tuple[str, str],
    opt: list[str],
    score: np.ndarray,
    extra: dict[str, np.ndarray],
    w: np.ndarray,
    crit: list[str],
    col: str,
) -> OpsReport:
    tab = pd.DataFrame({"option": opt, **extra, col: score})
    tab["rank"] = tab[col].rank(ascending=False, method="min").astype(int)
    tab = tab.sort_values("rank").reset_index(drop=True)
    best = str(tab["option"].iloc[0])
    gap = float(tab[col].iloc[0] - tab[col].iloc[1])
    lines = [
        M(
            "Best option: {b} ({s}); next {n} ({s2}).",
            "Pilihan terbaik: {b} ({s}); berikutnya {n} ({s2}).",
            b=best,
            s=fmt(float(tab[col].iloc[0]), 4),
            n=str(tab["option"].iloc[1]),
            s2=fmt(float(tab[col].iloc[1]), 4),
        ),
        M(
            "The gap is {g}. If it is small, check how sure you are of the weights with pm.weight_sensitivity(...).",
            "Selisihnya {g}. Bila kecil, periksa seberapa yakin bobotnya dengan pm.weight_sensitivity(...).",
            g=fmt(gap, 4),
        ),
    ]
    return ops_report(
        method=method,
        about=about,
        sections=[
            Section(
                ("Ranking", "Peringkat"),
                list(lines),
                table=tab,
                table_id_columns={
                    "option": "pilihan",
                    "rank": "peringkat",
                    "score": "skor",
                    "closeness": "kedekatan",
                },
                digits=4,
            )
        ],
        values={
            "best": best,
            "scores": dict(zip(tab["option"], tab[col], strict=True)),
            "weights": dict(zip(crit, w.tolist(), strict=True)),
        },
        tables={"ranking": tab},
    )


def weight_sensitivity(
    scores: Any,
    weights: Any,
    benefit: Any = None,
    criterion: str | int | None = None,
    method: str = "topsis",
    options: Sequence[Any] | None = None,
    criteria: Sequence[Any] | None = None,
    steps: int = 21,
) -> OpsReport:
    """How the ranking changes when one criterion's weight moves from 0 to 1.

    The other weights keep their proportions. Reports the weights at which the
    best option changes, for every criterion (or the one named).
    """
    X, w, b, opt, crit = _decision(scores, weights, benefit, options, criteria)
    how = check_choice(method, "method", ("topsis", "saw"))
    fn = topsis if how == "topsis" else saw
    targets = (
        range(len(crit))
        if criterion is None
        else [crit.index(str(criterion)) if not isinstance(criterion, int) else criterion]
    )
    grid = np.linspace(0, 1, int(steps))
    rows = []
    for j in targets:
        others = np.delete(w, j)
        for g in grid:
            ww = np.empty_like(w)
            ww[j] = g
            ww[np.arange(w.size) != j] = (1 - g) * (
                others / others.sum() if others.sum() > 0 else np.ones(others.size) / others.size
            )
            if ww.sum() == 0:
                continue
            rep = fn(X, ww, b, options=opt, criteria=crit)
            rows.append({"criterion": crit[j], "weight": g, "best": rep.values["best"]})
    tab = pd.DataFrame(rows)
    base_best = fn(X, w, b, options=opt, criteria=crit).values["best"]
    lines = []
    ranges = []
    for c, part in tab.groupby("criterion", sort=False):
        same = part["best"].to_numpy() == base_best
        wts = part["weight"].to_numpy()
        now = float(w[crit.index(str(c))])
        if same.all():
            lines.append(
                M(
                    "{c}: {b} stays best for every weight.",
                    "{c}: {b} tetap terbaik untuk setiap bobot.",
                    c=c,
                    b=base_best,
                )
            )
            ranges.append({"criterion": c, "weight_now": now, "stays_best_from": 0.0, "stays_best_to": 1.0})
            continue
        i = int(np.argmin(np.abs(wts - now)))
        lo = hi = i
        while lo > 0 and same[lo - 1]:
            lo -= 1
        while hi < len(same) - 1 and same[hi + 1]:
            hi += 1
        lines.append(
            M(
                "{c}: {b} stays best while this weight is between about {lo} and {hi} (now {now}); outside that, {o} wins.",
                "{c}: {b} tetap terbaik selama bobot ini kira-kira antara {lo} dan {hi} (saat ini {now}); di luar itu, {o} menang.",
                c=c,
                b=base_best,
                lo=fmt(float(wts[lo]), 2),
                hi=fmt(float(wts[hi]), 2),
                now=fmt(now, 2),
                o=", ".join(dict.fromkeys(part["best"][~same])),
            )
        )
        ranges.append(
            {
                "criterion": c,
                "weight_now": now,
                "stays_best_from": float(wts[lo]),
                "stays_best_to": float(wts[hi]),
            }
        )
    range_tab = pd.DataFrame(ranges)
    return ops_report(
        method=("Weight sensitivity analysis", "Analisis sensitivitas bobot"),
        about=(
            "Checks whether the winner depends on the exact weights, by moving one weight at a time.",
            "Memeriksa apakah pemenang bergantung pada bobot yang persis, dengan menggeser satu bobot setiap kali.",
        ),
        sections=[Section(("Sensitivity", "Sensitivitas"), list(lines))],
        values={"best": base_best},
        tables={"sensitivity": tab, "ranges": range_tab},
    )
