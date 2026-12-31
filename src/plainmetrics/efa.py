"""Exploratory factor analysis (EFA) explained in plain words.

EFA looks for a few hidden "factors" that explain why some questionnaire items
move together. For example, people who say they like parties also tend to say
they talk to many people: one factor, extraversion, may explain both answers.

>>> import plainmetrics as pm
>>> bfi = pm.datasets.load("bfi")
>>> fit = pm.efa(bfi, columns=[c for c in bfi.columns if c[0] in "ACENO" and c[1:].isdigit()])  # doctest: +SKIP
>>> print(fit)  # doctest: +SKIP

The numbers match R's ``psych`` package (version 2.4.1): ``fa()``, ``KMO()``,
``cortest.bartlett()``, ``fa.parallel()``, ``VSS()$map`` and
``factor.scores()``, with rotations from ``GPArotation``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from . import _efa_core as core
from ._advice_core import CITE, ISSUES, SOURCES
from ._methods_core import BiResult, MethodReport, Section, Text, bi_result, pick, register_advice
from ._result import format_number, format_p

__all__ = [
    "EFAResult",
    "MAPResult",
    "ParallelResult",
    "bartlett_sphericity",
    "efa",
    "kmo",
    "map_test",
    "parallel_analysis",
]

METHODS = ("minres", "uls", "ml", "pa")
ROTATIONS = ("oblimin", "quartimin", "promax", "geomin", "geominQ", "geominT", "varimax", "quartimax", "none")
SCORES = ("regression", "bartlett", "tenberge")
CORRELATIONS = ("pearson", "spearman")
MISSING = ("pairwise", "listwise")

_PREFIX = {"minres": "MR", "uls": "ULS", "ml": "ML", "pa": "PA"}

_METHOD_NAMES: dict[str, Text] = {
    "minres": ("minimum residual (minres)", "minimum residual (minres)"),
    "uls": ("unweighted least squares (ULS)", "unweighted least squares (ULS)"),
    "ml": ("maximum likelihood (ML)", "maximum likelihood (ML)"),
    "pa": ("principal axis factoring (PAF)", "principal axis factoring (PAF)"),
}

_ROTATION_NAMES: dict[str, Text] = {
    "oblimin": ("oblimin (oblique: factors may correlate)", "oblimin (oblik: faktor boleh berkorelasi)"),
    "promax": ("promax (oblique: factors may correlate)", "promax (oblik: faktor boleh berkorelasi)"),
    "geominQ": ("geomin (oblique: factors may correlate)", "geomin (oblik: faktor boleh berkorelasi)"),
    "geominT": (
        "geomin (orthogonal: factors kept uncorrelated)",
        "geomin (ortogonal: faktor dibuat tidak berkorelasi)",
    ),
    "varimax": (
        "varimax (orthogonal: factors kept uncorrelated)",
        "varimax (ortogonal: faktor dibuat tidak berkorelasi)",
    ),
    "quartimax": (
        "quartimax (orthogonal: factors kept uncorrelated)",
        "quartimax (ortogonal: faktor dibuat tidak berkorelasi)",
    ),
    "none": ("none (unrotated)", "tanpa rotasi"),
}

_SCORE_NAMES: dict[str, Text] = {
    "regression": ("regression (Thurstone)", "regresi (Thurstone)"),
    "bartlett": ("Bartlett", "Bartlett"),
    "tenberge": (
        "ten Berge (keeps the factor correlations)",
        "ten Berge (mempertahankan korelasi antarfaktor)",
    ),
}

# ---------------------------------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------------------------------

_SOURCES: dict[str, tuple[str, str]] = {
    "kaiser1974": (
        "Kaiser, 1974",
        "Kaiser, H. F. (1974). An index of factorial simplicity. Psychometrika, 39(1), 31-36.",
    ),
    "bartlett1950": (
        "Bartlett, 1950",
        "Bartlett, M. S. (1950). Tests of significance in factor analysis. British Journal of Psychology "
        "(Statistical Section), 3(2), 77-85.",
    ),
    "horn1965": (
        "Horn, 1965",
        "Horn, J. L. (1965). A rationale and test for the number of factors in factor analysis. Psychometrika, "
        "30(2), 179-185.",
    ),
    "velicer1976": (
        "Velicer, 1976",
        "Velicer, W. F. (1976). Determining the number of components from the matrix of partial correlations. "
        "Psychometrika, 41(3), 321-327.",
    ),
    "kaiser1960": (
        "Kaiser, 1960",
        "Kaiser, H. F. (1960). The application of electronic computers to factor analysis. Educational and "
        "Psychological Measurement, 20(1), 141-151.",
    ),
    "fabrigar1999": (
        "Fabrigar et al., 1999",
        "Fabrigar, L. R., Wegener, D. T., MacCallum, R. C., & Strahan, E. J. (1999). Evaluating the use of "
        "exploratory factor analysis in psychological research. Psychological Methods, 4(3), 272-299.",
    ),
    "hayton2004": (
        "Hayton et al., 2004",
        "Hayton, J. C., Allen, D. G., & Scarpello, V. (2004). Factor retention decisions in exploratory factor "
        "analysis: A tutorial on parallel analysis. Organizational Research Methods, 7(2), 191-205.",
    ),
    "maccallum1999": (
        "MacCallum et al., 1999",
        "MacCallum, R. C., Widaman, K. F., Zhang, S., & Hong, S. (1999). Sample size in factor analysis. "
        "Psychological Methods, 4(1), 84-99.",
    ),
    "tabachnick2019": (
        "Tabachnick & Fidell, 2019",
        "Tabachnick, B. G., & Fidell, L. S. (2019). Using Multivariate Statistics (7th ed.). Pearson.",
    ),
    "costello2005": (
        "Costello & Osborne, 2005",
        "Costello, A. B., & Osborne, J. W. (2005). Best practices in exploratory factor analysis: Four "
        "recommendations for getting the most from your analysis. Practical Assessment, Research, and "
        "Evaluation, 10(7), 1-9.",
    ),
    "howard2016": (
        "Howard, 2016",
        "Howard, M. C. (2016). A review of exploratory factor analysis decisions and overview of current "
        "practices: What we are doing and how can we improve? International Journal of Human-Computer "
        "Interaction, 32(1), 51-62.",
    ),
    "child2006": (
        "Child, 2006",
        "Child, D. (2006). The Essentials of Factor Analysis (3rd ed.). Continuum.",
    ),
    "hofmann1978": (
        "Hofmann, 1978",
        "Hofmann, R. J. (1978). Complexity and simplicity as objective indices descriptive of factor solutions. "
        "Multivariate Behavioral Research, 13(2), 247-250.",
    ),
    "hu_bentler1999": (
        "Hu & Bentler, 1999",
        "Hu, L., & Bentler, P. M. (1999). Cutoff criteria for fit indexes in covariance structure analysis: "
        "Conventional criteria versus new alternatives. Structural Equation Modeling, 6(1), 1-55.",
    ),
    "browne_cudeck1993": (
        "Browne & Cudeck, 1993",
        "Browne, M. W., & Cudeck, R. (1993). Alternative ways of assessing model fit. In K. A. Bollen & "
        "J. S. Long (Eds.), Testing Structural Equation Models (pp. 136-162). Sage.",
    ),
    "nunnally1978": (
        "Nunnally, 1978",
        "Nunnally, J. C. (1978). Psychometric Theory (2nd ed.). McGraw-Hill.",
    ),
    "cronbach1951": (
        "Cronbach, 1951",
        "Cronbach, L. J. (1951). Coefficient alpha and the internal structure of tests. Psychometrika, "
        "16(3), 297-334.",
    ),
    "revelle_psych": (
        "Revelle, 2024",
        "Revelle, W. (2024). psych: Procedures for Psychological, Psychometric, and Personality Research "
        "(R package version 2.4.1). Northwestern University.",
    ),
    "grice2001": (
        "Grice, 2001",
        "Grice, J. W. (2001). Computing and evaluating factor scores. Psychological Methods, 6(4), 430-450.",
    ),
}

for _key, (_cite, _full) in _SOURCES.items():
    SOURCES.setdefault(_key, _full)
    CITE.setdefault(_key, _cite)
ISSUES.setdefault("efa", ("Exploratory factor analysis", "Analisis faktor eksploratori"))

#: Keys of the checks that :func:`plainmetrics.advise` weighs for an EFA.
CHECK_KEYS = (
    "efa_kmo",
    "efa_msa",
    "efa_bartlett",
    "efa_sample_size",
    "efa_n_factors",
    "efa_convergence",
    "efa_heywood",
    "efa_weak_items",
    "efa_cross_loadings",
    "efa_few_items",
    "efa_rotation",
    "efa_fit",
    "efa_alpha",
)


# ---------------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------------


def _f2(x: float) -> str:
    return f"{x:.2f}"


def _f3(x: float) -> str:
    return f"{x:.3f}"


def _p_text(p: float) -> str:
    text = format_p(p)
    return f"p {text}" if text.startswith("<") else f"p = {text}"


def _list(names: list[str], language: str = "en", limit: int = 8) -> str:
    names = [str(n) for n in names]
    extra = len(names) - limit
    if extra > 0:
        names = names[:limit]
    word = "dan" if language == "id" else "and"
    if not names:
        return ""
    text = names[0] if len(names) == 1 else ", ".join(names[:-1]) + f" {word} " + names[-1]
    if extra > 0:
        text += f" (+{extra} lainnya)" if language == "id" else f" (+{extra} more)"
    return text


def _both_lists(names: list[str], limit: int = 8) -> tuple[str, str]:
    return _list(names, "en", limit), _list(names, "id", limit)


def _require_matplotlib() -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError as err:  # pragma: no cover - depends on the environment
        raise ImportError('Plots need matplotlib: pip install "plainmetrics[plots]"') from err
    return plt


def _check_choice(value: str, options: tuple[str, ...], name: str) -> str:
    if not isinstance(value, str) or value.lower() not in [o.lower() for o in options]:
        raise ValueError(f"{name}={value!r} is not available. Choose one of: {', '.join(options)}.")
    for o in options:
        if o.lower() == value.lower():
            return o
    return value  # pragma: no cover


def _normalise_rotation(rotation: str | None) -> str:
    if rotation is None:
        return "none"
    rot = _check_choice(rotation, ROTATIONS, "rotation")
    return {"quartimin": "oblimin", "geomin": "geominQ"}.get(rot, rot)


def _max_factors(p: int) -> int:
    """The largest number of factors with non-negative degrees of freedom."""
    k = 0
    while k + 1 < p and p * (p - 1) / 2 - p * (k + 1) + (k + 1) * k / 2 >= 0:
        k += 1
    return max(k, 1)


class EFACheck(BiResult):
    """A check of this module: a :class:`~plainmetrics.Result` with English and Indonesian text.

    Counting checks (such as the number of weak items) have no single test
    statistic, so the empty "Numbers" line is left out of the explanation.
    """

    def _rows(self, level: str | None = None, language: str | None = None) -> list[tuple[str, str]]:
        return [row for row in super()._rows(level, language) if row[1]]


def _check(**kwargs: Any) -> BiResult:
    res = bi_result(**kwargs)
    res.__class__ = EFACheck
    return res


# ---------------------------------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------------------------------


@dataclass
class _Input:
    names: list[str]
    r: np.ndarray
    x: np.ndarray | None
    n_obs: int | None
    np_obs: np.ndarray | None
    from_matrix: bool
    notes: list[Text] = field(default_factory=list)
    n_rows: int | None = None
    n_complete: int | None = None
    frame: pd.DataFrame | None = None


def _looks_square_matrix(values: np.ndarray) -> bool:
    return values.ndim == 2 and values.shape[0] == values.shape[1] and not np.isnan(values).any()


def _prepare(
    data: Any,
    *,
    columns: list[str] | None = None,
    correlation: str = "pearson",
    missing: str = "pairwise",
    n_obs: int | None = None,
) -> _Input:
    """Turn raw data or a correlation matrix into what the analysis needs, with helpful errors."""
    correlation = str(correlation).lower()
    if correlation in ("polychoric", "tetrachoric", "poly", "tet"):
        raise ValueError(
            f"correlation={correlation!r} is not available yet in plainmetrics. Use correlation='spearman' for "
            "Likert items (it ranks the answers), or compute polychoric correlations elsewhere (R: "
            "psych::polychoric) and pass the correlation matrix with n_obs=."
        )
    correlation = _check_choice(correlation, CORRELATIONS, "correlation")
    missing = _check_choice(missing, MISSING, "missing")
    if n_obs is not None:
        if not isinstance(n_obs, (int, np.integer)) or isinstance(n_obs, bool) or n_obs < 3:
            raise ValueError(f"n_obs must be a whole number of people (rows) of at least 3, not {n_obs!r}.")
        n_obs = int(n_obs)
    if isinstance(data, np.ndarray):
        if data.ndim != 2:
            raise ValueError("Pass a table: a 2-D array or a pandas DataFrame with one column per item.")
        frame = pd.DataFrame(data, columns=[f"V{i + 1}" for i in range(data.shape[1])])
    elif isinstance(data, pd.DataFrame):
        frame = data
    else:
        raise TypeError(
            "Pass a pandas DataFrame (one column per item, one row per person) or a correlation matrix, "
            f"not {type(data).__name__}."
        )
    if columns is not None:
        cols = [str(c) for c in columns] if not isinstance(columns, str) else [columns]
        lost = [c for c in cols if c not in frame.columns]
        if lost:
            have = ", ".join(map(str, frame.columns))
            raise KeyError(f"Column(s) not found: {', '.join(lost)}. The data has: {have}.")
        frame = frame[cols]
    # A correlation matrix stored with a column of names (as pm.datasets.load("harman74") gives).
    text_cols = [c for c in frame.columns if not pd.api.types.is_numeric_dtype(frame[c])]
    if len(text_cols) == 1 and frame.shape[0] == frame.shape[1] - 1:
        num = frame.drop(columns=text_cols)
        vals = num.to_numpy(dtype=float)
        if _looks_square_matrix(vals) and core.is_correlation(vals):
            frame = pd.DataFrame(vals, index=frame[text_cols[0]].astype(str).tolist(), columns=num.columns)
            text_cols = []
    if text_cols:
        raise ValueError(
            f"These columns are not numbers: {', '.join(map(str, text_cols))}. Pick the item columns with "
            "columns=[...], or convert the answers to numbers first."
        )
    if frame.shape[1] < 3:
        raise ValueError(f"Factor analysis needs at least 3 items (columns); the data has {frame.shape[1]}.")
    names = [str(c) for c in frame.columns]
    values = frame.to_numpy(dtype=float)
    notes: list[Text] = []
    if (
        _looks_square_matrix(values)
        and np.allclose(values, values.T, atol=1e-8)
        and np.all(np.diag(values) > 0)
    ):
        is_cor = core.is_correlation(values)
        is_square_frame = isinstance(data, np.ndarray) or [str(i) for i in frame.index] == names
        if is_cor or is_square_frame:
            r = values if is_cor else core.cov2cor(values)
            if not is_cor:
                notes.append(
                    (
                        "A covariance matrix was given; it was turned into correlations.",
                        "Yang diberikan adalah matriks kovarians; matriks itu diubah menjadi korelasi.",
                    )
                )
            if correlation != "pearson":
                notes.append(
                    (
                        "A matrix was given, so correlation= was not used.",
                        "Yang diberikan adalah matriks, jadi correlation= tidak dipakai.",
                    )
                )
            return _Input(
                names=names, r=(r + r.T) / 2, x=None, n_obs=n_obs, np_obs=None, from_matrix=True, notes=notes
            )
    if values.shape[0] < 3:
        raise ValueError(
            f"Factor analysis needs data from several people; the data has {values.shape[0]} rows."
        )
    counts = np.sum(~np.isnan(values), axis=0)
    empty = [n for n, c in zip(names, counts, strict=True) if c < 3]
    if empty:
        raise ValueError(
            f"These columns have fewer than 3 answers: {', '.join(empty)}. Drop them with columns=[...]."
        )
    sds = np.nanstd(values, axis=0)
    flat = [n for n, s in zip(names, sds, strict=True) if not s > 0]
    if flat:
        raise ValueError(
            f"These columns have the same value for everyone, so they cannot correlate with anything: "
            f"{', '.join(flat)}. Drop them with columns=[...]."
        )
    n_rows = values.shape[0]
    complete = ~np.isnan(values).any(axis=1)
    n_complete = int(complete.sum())
    if missing == "listwise":
        if n_complete < 3:
            raise ValueError(
                f"Only {n_complete} row(s) have an answer to every item. Use missing='pairwise' or fewer columns."
            )
        values = values[complete]
        if n_complete < n_rows:
            notes.append(
                (
                    f"{n_rows - n_complete} rows with a missing answer were left out (missing='listwise').",
                    f"{n_rows - n_complete} baris dengan jawaban kosong tidak dipakai (missing='listwise').",
                )
            )
    r = core.correlation_matrix(values, correlation, "pairwise")
    if np.isnan(r).any():
        i, j = np.argwhere(np.isnan(r))[0]
        raise ValueError(
            f"The correlation of {names[i]} and {names[j]} cannot be computed: too few people answered both, "
            "or one of them does not vary among those people. Drop one of the two columns."
        )
    if n_obs is not None and n_obs != values.shape[0]:
        notes.append(
            (
                "n_obs was ignored because raw data were given; the number of rows was used.",
                "n_obs diabaikan karena yang diberikan adalah data mentah; jumlah baris yang dipakai.",
            )
        )
    return _Input(
        names=names,
        r=r,
        x=values,
        n_obs=int(values.shape[0]),
        np_obs=core.pairwise_counts(values),
        from_matrix=False,
        notes=notes,
        n_rows=n_rows,
        n_complete=n_complete,
        frame=frame,
    )


# ---------------------------------------------------------------------------------------------------
# KMO and Bartlett
# ---------------------------------------------------------------------------------------------------

_KMO_LABELS: list[tuple[float, Text]] = [
    (0.90, ("marvellous", "luar biasa")),
    (0.80, ("meritorious (very good)", "sangat baik")),
    (0.70, ("middling (good enough)", "cukup baik")),
    (0.60, ("mediocre (acceptable)", "sedang (masih dapat diterima)")),
    (0.50, ("miserable (poor)", "buruk")),
    (0.0, ("unacceptable", "tidak dapat diterima")),
]


def _kmo_label(value: float) -> Text:
    for cut, lab in _KMO_LABELS:
        if value >= cut:
            return lab
    return _KMO_LABELS[-1][1]  # pragma: no cover


def _kmo_results(names: list[str], r: np.ndarray) -> tuple[BiResult, BiResult, float, pd.Series]:
    overall, per = core.kmo(r)
    msa = pd.Series(per, index=names, name="MSA")
    lab = _kmo_label(overall)
    howto = (
        "KMO runs from 0 to 1. Kaiser (1974) calls .90 and above marvellous, .80s meritorious, .70s middling, "
        ".60s mediocre, .50s miserable and below .50 unacceptable.",
        "KMO bernilai 0 sampai 1. Kaiser (1974) menyebut .90 ke atas luar biasa, .80-an sangat baik, .70-an "
        "cukup baik, .60-an sedang, .50-an buruk, dan di bawah .50 tidak dapat diterima.",
    )
    if overall >= 0.60:
        problem: bool | None = False
        verdict = (
            f"KMO = {_f2(overall)}, which Kaiser (1974) calls {lab[0]}. The items share enough to look for factors.",
            f"KMO = {_f2(overall)}, yang oleh Kaiser (1974) disebut {lab[1]}. Item-item cukup banyak berbagi "
            "informasi untuk dicari faktornya.",
        )
        meaning = (
            "The correlations between items are mostly due to what they have in common, not to pairs of items "
            "that only resemble each other.",
            "Korelasi antar-item sebagian besar berasal dari hal yang sama-sama mereka ukur, bukan dari pasangan "
            "item yang kebetulan mirip.",
        )
        nxt = ("Go on with the factor analysis.", "Lanjutkan analisis faktor.")
    elif overall >= 0.50:
        problem = None
        verdict = (
            f"KMO = {_f2(overall)}, which Kaiser (1974) calls {lab[0]}: just above the .50 floor.",
            f"KMO = {_f2(overall)}, yang oleh Kaiser (1974) disebut {lab[1]}: baru sedikit di atas batas .50.",
        )
        meaning = (
            "The items share only a little. Factors may come out weak and unstable.",
            "Item-item hanya sedikit berbagi informasi. Faktor yang muncul bisa lemah dan tidak stabil.",
        )
        nxt = (
            "Look at the per-item MSA values and consider dropping the lowest items, then run it again.",
            "Lihat nilai MSA tiap item dan pertimbangkan membuang item yang paling rendah, lalu jalankan lagi.",
        )
    else:
        problem = True
        verdict = (
            f"KMO = {_f2(overall)}, below .50, which Kaiser (1974) calls unacceptable.",
            f"KMO = {_f2(overall)}, di bawah .50, yang oleh Kaiser (1974) disebut tidak dapat diterima.",
        )
        meaning = (
            "The items do not share enough for factor analysis: their correlations are mostly specific to pairs.",
            "Item-item tidak cukup berbagi informasi untuk analisis faktor: korelasinya kebanyakan hanya antar "
            "pasangan tertentu.",
        )
        nxt = (
            "Do not interpret factors yet. Drop the items with the lowest MSA, check the item wording and coding, "
            "or collect more data.",
            "Jangan menafsirkan faktor dulu. Buang item dengan MSA terendah, periksa kalimat dan pengodean item, "
            "atau kumpulkan data lagi.",
        )
    res_kmo = _check(
        key="efa_kmo",
        outcome="ok" if problem is False else ("poor" if problem else "borderline"),
        test=(
            "Kaiser-Meyer-Olkin (KMO) measure of sampling adequacy",
            "Ukuran kecukupan sampel Kaiser-Meyer-Olkin (KMO)",
        ),
        checks=(
            "Do the items share enough to be explained by common factors? KMO (Kaiser-Meyer-Olkin) compares the "
            "correlations between items with their partial correlations (what is left between two items once "
            "all the others are taken out).",
            "Apakah item-item cukup berbagi informasi untuk dijelaskan oleh faktor bersama? KMO "
            "(Kaiser-Meyer-Olkin) membandingkan korelasi antar-item dengan korelasi parsialnya (sisa hubungan dua "
            "item setelah pengaruh item lain dikeluarkan).",
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        problem=problem,
        statistic=overall,
        statistic_name="KMO",
        how_to_read=howto,
        details={"kmo": overall, "msa": msa.to_dict(), "label": lab[0]},
    )
    low = msa[msa < 0.50]
    if len(low):
        en, id_ = _both_lists([f"{k} ({_f3(v)})" for k, v in low.items()])
        problem_i: bool | None = True
        verdict_i = (
            f"{len(low)} item(s) have an MSA below .50: {en}.",
            f"{len(low)} item memiliki MSA di bawah .50: {id_}.",
        )
        meaning_i = (
            "These items share little with the rest, so no factor will explain them well.",
            "Item-item ini hanya sedikit berbagi dengan item lain, sehingga tidak ada faktor yang bisa "
            "menjelaskannya dengan baik.",
        )
        nxt_i = (
            "Drop the item with the lowest MSA, run the analysis again, and repeat while any item stays below .50.",
            "Buang item dengan MSA terendah, jalankan lagi analisisnya, dan ulangi selama masih ada item di bawah .50.",
        )
    else:
        problem_i = False
        lowest = msa.idxmin()
        verdict_i = (
            f"Every item has an MSA of .50 or more (lowest: {lowest}, {_f2(float(msa.min()))}).",
            f"Semua item memiliki MSA .50 atau lebih (terendah: {lowest}, {_f2(float(msa.min()))}).",
        )
        meaning_i = (
            "Each item shares enough with the others to belong in the analysis.",
            "Setiap item cukup berbagi dengan item lain sehingga layak masuk analisis.",
        )
        nxt_i = ("Keep all items for now.", "Pertahankan semua item untuk saat ini.")
    res_msa = _check(
        key="efa_msa",
        outcome="low" if len(low) else "ok",
        test=("Item sampling adequacy (MSA per item)", "Kecukupan sampel per item (MSA)"),
        checks=(
            "Is each single item suitable? MSA (measure of sampling adequacy) is the KMO of one item.",
            "Apakah setiap item layak? MSA (measure of sampling adequacy) adalah nilai KMO untuk satu item.",
        ),
        verdict=verdict_i,
        meaning=meaning_i,
        next_step=nxt_i,
        problem=problem_i,
        statistic=float(msa.min()),
        statistic_name="lowest MSA",
        how_to_read=(
            "Items below .50 are unacceptable (Kaiser, 1974); drop them one at a time, lowest first.",
            "Item di bawah .50 tidak dapat diterima (Kaiser, 1974); buang satu per satu, mulai dari yang terendah.",
        ),
        details={"msa": msa.to_dict(), "low": low.to_dict()},
    )
    return res_kmo, res_msa, overall, msa


def _bartlett_result(r: np.ndarray, n: int | None, alpha: float = 0.05) -> BiResult:
    p = r.shape[0]
    test = ("Bartlett's test of sphericity", "Uji sferisitas Bartlett")
    checks = (
        "Are the items correlated at all? Bartlett's test asks whether the correlation matrix could be an "
        "identity matrix (every correlation zero), in which case there would be nothing to factor.",
        "Apakah item-item saling berkorelasi? Uji Bartlett menanyakan apakah matriks korelasi bisa berupa "
        "matriks identitas (semua korelasi nol); kalau ya, tidak ada yang bisa difaktorkan.",
    )
    if n is None:
        return _check(
            key="efa_bartlett",
            outcome="no_n",
            test=test,
            checks=checks,
            verdict=(
                "Bartlett's test needs the number of people (n_obs), which was not given.",
                "Uji Bartlett membutuhkan jumlah responden (n_obs), yang tidak diberikan.",
            ),
            meaning=(
                "Without the sample size the test cannot be run.",
                "Tanpa ukuran sampel, uji ini tidak bisa dijalankan.",
            ),
            next_step=(
                "Pass n_obs= (the number of people behind the correlation matrix).",
                "Berikan n_obs= (jumlah responden di balik matriks korelasi).",
            ),
            problem=None,
            details={"df": p * (p - 1) / 2},
        )
    stat, df, pval = core.bartlett(r, n)
    if pval < alpha:
        problem: bool | None = False
        verdict = (
            f"The items are correlated: chi-square({df:.0f}) = {format_number(stat, 2)}, {_p_text(pval)}.",
            f"Item-item saling berkorelasi: chi-square({df:.0f}) = {format_number(stat, 2)}, {_p_text(pval)}.",
        )
        meaning = (
            "There is shared variation to look for factors in. In large samples this test is almost always "
            "significant, so it is a minimum condition, not proof of a good factor structure.",
            "Ada variasi bersama yang bisa dicari faktornya. Pada sampel besar uji ini hampir selalu signifikan, "
            "jadi ini hanya syarat minimum, bukan bukti struktur faktor yang baik.",
        )
        nxt = ("Go on; also read the KMO.", "Lanjutkan; baca juga nilai KMO.")
    else:
        problem = True
        verdict = (
            f"The items are not clearly correlated: chi-square({df:.0f}) = {format_number(stat, 2)}, "
            f"{_p_text(pval)}.",
            f"Item-item tidak jelas berkorelasi: chi-square({df:.0f}) = {format_number(stat, 2)}, {_p_text(pval)}.",
        )
        meaning = (
            "The correlations could all be zero, so there is little or nothing for factors to explain.",
            "Semua korelasi bisa saja nol, sehingga hampir tidak ada yang bisa dijelaskan oleh faktor.",
        )
        nxt = (
            "Do not run a factor analysis on these items; check the data and the coding of the items.",
            "Jangan lakukan analisis faktor pada item-item ini; periksa data dan pengodean item.",
        )
    return _check(
        key="efa_bartlett",
        outcome="ok" if problem is False else "not_significant",
        test=test,
        checks=checks,
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        problem=problem,
        statistic=stat,
        p_value=pval,
        alpha=alpha,
        statistic_name="chi-square",
        how_to_read=(
            f"A p-value below {alpha:g} means the items are correlated, which factor analysis needs "
            "(Bartlett, 1950).",
            f"p-value di bawah {alpha:g} berarti item-item berkorelasi, yang memang dibutuhkan analisis faktor "
            "(Bartlett, 1950).",
        ),
        details={"chisq": stat, "df": df, "n_obs": n},
    )


def kmo(
    data: Any, *, columns: list[str] | None = None, correlation: str = "pearson", missing: str = "pairwise"
) -> BiResult:
    """Kaiser-Meyer-Olkin (KMO) measure of sampling adequacy, overall and per item.

    Parameters
    ----------
    data : DataFrame or array
        Raw answers (one column per item) or a correlation matrix.
    columns : list of str, optional
        The item columns to use. Default: every column.
    correlation : {"pearson", "spearman"}
    missing : {"pairwise", "listwise"}

    Returns
    -------
    Result
        ``statistic`` is the overall KMO; ``details["msa"]`` holds the MSA of
        each item. Matches ``psych::KMO``.
    """
    inp = _prepare(data, columns=columns, correlation=correlation, missing=missing)
    r_pd, not_pd = core.cor_smooth(inp.r)
    res, res_items, _overall, msa = _kmo_results(inp.names, r_pd)
    res.details["smoothed"] = not_pd
    res.details["items"] = res_items
    res.details["msa_table"] = pd.DataFrame({"MSA": msa})
    return res


def bartlett_sphericity(
    data: Any,
    n_obs: int | None = None,
    *,
    alpha: float = 0.05,
    columns: list[str] | None = None,
    correlation: str = "pearson",
    missing: str = "pairwise",
) -> BiResult:
    """Bartlett's test that the items are uncorrelated (sphericity).

    Parameters
    ----------
    data : DataFrame or array
        Raw answers or a correlation matrix (then give ``n_obs``).
    n_obs : int, optional
        Number of people behind a correlation matrix. Ignored for raw data,
        where the number of rows is used.
    alpha : float, default 0.05

    Returns
    -------
    Result
        Chi-square, degrees of freedom (``details["df"]``) and p-value, as
        ``psych::cortest.bartlett``.
    """
    from ._compat import check_alpha

    alpha = check_alpha(alpha)
    inp = _prepare(data, columns=columns, correlation=correlation, missing=missing, n_obs=n_obs)
    return _bartlett_result(core.cor_smooth(inp.r)[0], inp.n_obs, alpha)


# ---------------------------------------------------------------------------------------------------
# Parallel analysis and MAP
# ---------------------------------------------------------------------------------------------------


def _standalone_report(
    title: Text, method: Text, about: Text, sections: list[Section], result: BiResult, fitted: Any
) -> MethodReport:
    return MethodReport(
        title=f"Checks for {title[0]}",
        title_id=f"Pemeriksaan {title[1]}",
        results=[result],
        notes=[],
        method=method,
        about=about,
        sections=sections,
        tables={s.title[0]: s.table for s in sections if s.table is not None},
        fitted=fitted,
    )


class _Explains:
    """Shared printing for the result objects of this module."""

    def _pm_report(self, alpha: float = 0.05, checks: bool = True) -> MethodReport:  # pragma: no cover
        raise NotImplementedError

    def report(self, alpha: float = 0.05, checks: bool = True) -> MethodReport:
        """The full reading as a :class:`~plainmetrics.MethodReport`."""
        return self._pm_report(alpha=alpha, checks=checks)

    def explain(self, level: str | None = None, language: str | None = None) -> str:
        """Everything in plain words: the reading, then each check in full."""
        return self._pm_report().explain(level, language)

    def summary(self, language: str | None = None) -> str:
        """The reading with one line per check."""
        return self._pm_report().summary(language)

    def to_markdown(self, level: str | None = None, language: str | None = None) -> str:
        """The explanation as Markdown."""
        return self._pm_report().to_markdown(level, language)

    def _repr_html_(self) -> str:
        return self._pm_report()._repr_html_()

    def __str__(self) -> str:
        return self.explain()


@dataclass(repr=False)
class ParallelResult(_Explains):
    """Horn's parallel analysis, as ``psych::fa.parallel``.

    Attributes
    ----------
    table : DataFrame
        One row per factor/component number: observed eigenvalues of the
        components (``pc_observed``) and of the factors (``fa_observed``),
        the mean and chosen quantile of the eigenvalues from random normal
        data (``pc_sim_mean``, ``pc_sim_q``, ``fa_sim_mean``, ``fa_sim_q``)
        and, when raw data were given and ``resample=True``, from resampled
        data (``pc_resampled_q``, ``fa_resampled_q``).
    n_factors : int
        Number of factors whose observed eigenvalue is above the simulated
        quantile (psych's ``nfact``).
    n_components : int
        The same for components (psych's ``ncomp``).
    kaiser : int
        Number of component eigenvalues above 1 (the Kaiser rule).
    """

    table: pd.DataFrame
    n_factors: int
    n_components: int
    kaiser: int
    n_iter: int
    quantile: float
    n_obs: int
    seed: int | None
    method: str
    resampled: bool

    def __repr__(self) -> str:
        return f"ParallelResult(n_factors={self.n_factors}, n_components={self.n_components}, kaiser={self.kaiser})"

    def check(self) -> BiResult:
        """The parallel-analysis suggestion as a check."""
        q = f"the {self.quantile:.0%} quantile"
        q_id = f"kuantil {self.quantile:.0%}"
        same = self.n_factors == self.kaiser
        return _check(
            key="efa_parallel",
            outcome="agree" if same else "differ",
            test=("Parallel analysis (number of factors)", "Analisis paralel (jumlah faktor)"),
            checks=(
                "How many factors stand out above random noise? Parallel analysis (Horn, 1965) compares each "
                "eigenvalue (how much a factor explains) with what random data of the same size give.",
                "Berapa faktor yang menonjol di atas derau acak? Analisis paralel (Horn, 1965) membandingkan tiap "
                "eigenvalue (seberapa banyak yang dijelaskan sebuah faktor) dengan hasil dari data acak berukuran sama.",
            ),
            verdict=(
                f"Parallel analysis suggests {self.n_factors} factor(s) and {self.n_components} component(s); "
                f"the Kaiser rule (eigenvalues above 1) gives {self.kaiser}.",
                f"Analisis paralel menyarankan {self.n_factors} faktor dan {self.n_components} komponen; aturan "
                f"Kaiser (eigenvalue di atas 1) memberi {self.kaiser}.",
            ),
            meaning=(
                f"{self.n_factors} factor(s) explain more than {q} of {self.n_iter} random data sets would. "
                "Parallel analysis is one of the most accurate rules (Hayton et al., 2004); the Kaiser rule "
                "often keeps too many.",
                f"{self.n_factors} faktor menjelaskan lebih banyak daripada {q_id} dari {self.n_iter} data acak. "
                "Analisis paralel termasuk aturan paling akurat (Hayton et al., 2004); aturan Kaiser sering "
                "menyimpan terlalu banyak faktor.",
            ),
            next_step=(
                f"Fit pm.efa(data, n_factors={max(self.n_factors, 1)}) and also look at one factor fewer and one more.",
                f"Jalankan pm.efa(data, n_factors={max(self.n_factors, 1)}) dan lihat juga satu faktor lebih "
                "sedikit dan satu lebih banyak.",
            ),
            problem=None if not same else False,
            details={"n_factors": self.n_factors, "n_components": self.n_components, "kaiser": self.kaiser},
        )

    def _pm_report(self, alpha: float = 0.05, checks: bool = True) -> MethodReport:
        cols = ["pc_observed", "pc_sim_q", "fa_observed", "fa_sim_q"]
        tab = self.table[cols].head(min(len(self.table), 12)).rename_axis(None)
        sec = Section(
            title=("Observed eigenvalues against random data", "Eigenvalue amatan dibandingkan data acak"),
            lines=[
                (
                    f"Each observed eigenvalue is compared with the {self.quantile:.0%} quantile of "
                    f"{self.n_iter} random data sets of {self.n_obs} people.",
                    f"Setiap eigenvalue amatan dibandingkan dengan kuantil {self.quantile:.0%} dari "
                    f"{self.n_iter} data acak berisi {self.n_obs} orang.",
                )
            ],
            table=tab,
            table_id_columns={
                "pc_observed": "komponen_amatan",
                "pc_sim_q": "komponen_acak_q",
                "fa_observed": "faktor_amatan",
                "fa_sim_q": "faktor_acak_q",
            },
        )
        return _standalone_report(
            ("parallel analysis", "analisis paralel"),
            ("Parallel analysis (Horn, 1965)", "Analisis paralel (Horn, 1965)"),
            (
                "Parallel analysis keeps the factors that explain more than factors from random data would.",
                "Analisis paralel mempertahankan faktor yang menjelaskan lebih banyak daripada faktor dari data acak.",
            ),
            [sec],
            self.check(),
            self,
        )

    def plot(self, ax: Any = None) -> Any:
        """Scree plot with the parallel-analysis lines (returns the matplotlib Axes)."""
        return _scree_axes(self.table, ax=ax, quantile=self.quantile)


def _simulate_values(
    r_shape: int, n: int, rng: np.random.Generator, method: str
) -> tuple[np.ndarray, np.ndarray]:
    sim = rng.standard_normal((n, r_shape))
    c = np.asarray(np.corrcoef(sim, rowvar=False), dtype=float)
    return core.eigh_desc(c)[0], core.fa_values(c, method)


def parallel_analysis(
    data: Any,
    n_obs: int | None = None,
    *,
    n_iter: int = 20,
    seed: int | None = 1,
    quantile: float = 0.95,
    method: str = "minres",
    resample: bool = True,
    columns: list[str] | None = None,
    correlation: str = "pearson",
    missing: str = "pairwise",
) -> ParallelResult:
    """Horn's parallel analysis: how many factors beat random data?

    Like ``psych::fa.parallel(x, fa="both")``: the eigenvalues of the
    correlation matrix (components) and of the reduced matrix after a
    one-factor fit (factors) are compared with the ``quantile`` of the same
    eigenvalues in ``n_iter`` sets of random normal data with the same number
    of people and items.

    Parameters
    ----------
    data : DataFrame or array
        Raw answers, or a correlation matrix with ``n_obs``.
    n_obs : int, optional
        Number of people behind a correlation matrix (required then).
    n_iter : int, default 20
        Number of random data sets (psych's default). Use 100 or more for a
        final answer.
    seed : int or None, default 1
        Seed for the random numbers, so the answer can be repeated. ``None``
        gives a new answer each time.
    quantile : float, default 0.95
        Which quantile of the random eigenvalues to beat (psych's ``quant``).
    method : {"minres", "uls", "ml", "pa"}
        Factor method for the factor eigenvalues (psych's ``fm``).
    resample : bool, default True
        With raw data, also resample the observed answers (each column
        shuffled with replacement) and report those eigenvalues too.

    Returns
    -------
    ParallelResult
    """
    if not isinstance(n_iter, (int, np.integer)) or n_iter < 1:
        raise ValueError(f"n_iter must be a whole number of at least 1, not {n_iter!r}.")
    if not 0 < quantile < 1:
        raise ValueError(f"quantile must be between 0 and 1, for example 0.95, not {quantile!r}.")
    method = _check_choice(method, METHODS, "method")
    inp = _prepare(data, columns=columns, correlation=correlation, missing=missing, n_obs=n_obs)
    if inp.n_obs is None:
        raise ValueError(
            "Parallel analysis with a correlation matrix needs the number of people: pass n_obs=, for example "
            "parallel_analysis(R, n_obs=300)."
        )
    return _parallel(
        inp,
        n_iter=int(n_iter),
        seed=seed,
        quantile=quantile,
        method=method,
        resample=resample,
        correlation=correlation,
        missing=missing,
    )


def _parallel(
    inp: _Input,
    *,
    n_iter: int,
    seed: int | None,
    quantile: float,
    method: str,
    resample: bool,
    correlation: str,
    missing: str,
) -> ParallelResult:
    assert inp.n_obs is not None  # noqa: S101 - checked by callers
    p = inp.r.shape[0]
    n = inp.n_obs
    rng = np.random.default_rng(seed)
    pc_obs = core.eigh_desc(inp.r)[0]
    fa_obs = core.fa_values(inp.r, method)
    sim_pc = np.empty((n_iter, p))
    sim_fa = np.empty((n_iter, p))
    for i in range(n_iter):
        sim_pc[i], sim_fa[i] = _simulate_values(p, n, rng, method)
    table = pd.DataFrame(
        {
            "pc_observed": pc_obs,
            "pc_sim_mean": sim_pc.mean(axis=0),
            "pc_sim_q": np.quantile(sim_pc, quantile, axis=0),
            "fa_observed": fa_obs,
            "fa_sim_mean": sim_fa.mean(axis=0),
            "fa_sim_q": np.quantile(sim_fa, quantile, axis=0),
        },
        index=pd.RangeIndex(1, p + 1, name="number"),
    )
    did_resample = bool(resample and inp.x is not None)
    if did_resample and inp.x is not None:
        x = inp.x
        res_pc = np.empty((n_iter, p))
        res_fa = np.empty((n_iter, p))
        for i in range(n_iter):
            while True:
                idx = rng.integers(0, x.shape[0], size=(x.shape[0], p))
                samp = np.take_along_axis(x, idx, axis=0)
                c = core.correlation_matrix(samp, correlation, "pairwise")
                if not np.isnan(c).any():
                    break
            res_pc[i] = core.eigh_desc(c)[0]
            res_fa[i] = core.fa_values(c, method)
        table["pc_resampled_q"] = np.quantile(res_pc, quantile, axis=0)
        table["fa_resampled_q"] = np.quantile(res_fa, quantile, axis=0)
    return ParallelResult(
        table=table,
        n_factors=core.first_not_above(fa_obs, table["fa_sim_q"].to_numpy()),
        n_components=core.first_not_above(pc_obs, table["pc_sim_q"].to_numpy()),
        kaiser=int((pc_obs > 1).sum()),
        n_iter=n_iter,
        quantile=quantile,
        n_obs=n,
        seed=seed,
        method=method,
        resampled=did_resample,
    )


@dataclass(repr=False)
class MAPResult(_Explains):
    """Velicer's minimum average partial (MAP) test, as ``psych::VSS(...)$map``.

    Attributes
    ----------
    table : DataFrame
        Average squared partial correlation after removing 1, 2, ...
        components.
    n_factors : int
        The number of components with the smallest average (psych's choice).
    step0 : float
        The average squared correlation before any component is removed.
    """

    table: pd.DataFrame
    n_factors: int
    step0: float

    def __repr__(self) -> str:
        return f"MAPResult(n_factors={self.n_factors})"

    def check(self) -> BiResult:
        best = float(self.table["map"].min())
        extra: Text = ("", "")
        if self.step0 <= best:
            extra = (
                " The correlations before removing anything are already as small, so the items may share very little.",
                " Korelasi sebelum ada yang dikeluarkan sudah sama kecilnya, jadi item-item mungkin hanya sedikit "
                "berbagi.",
            )
        return _check(
            key="efa_map",
            outcome="ok",
            test=("Velicer's MAP test (number of factors)", "Uji MAP Velicer (jumlah faktor)"),
            checks=(
                "How many factors to keep? The MAP (minimum average partial) test removes one component at a time "
                "and keeps the number where the leftover correlations between items are smallest (Velicer, 1976).",
                "Berapa faktor yang dipertahankan? Uji MAP (minimum average partial) mengeluarkan satu komponen "
                "demi satu dan memilih jumlah saat sisa korelasi antar-item paling kecil (Velicer, 1976).",
            ),
            verdict=(
                f"The MAP test suggests {self.n_factors} factor(s) (average squared partial correlation "
                f"{format_number(best, 4)}).",
                f"Uji MAP menyarankan {self.n_factors} faktor (rata-rata kuadrat korelasi parsial "
                f"{format_number(best, 4)}).",
            ),
            meaning=(
                "After that many factors, what is left between the items is mostly noise." + extra[0],
                "Setelah sebanyak itu faktor, sisa hubungan antar-item sebagian besar hanya derau."
                + extra[1],
            ),
            next_step=(
                "Compare with parallel analysis; MAP tends to suggest fewer factors when they disagree.",
                "Bandingkan dengan analisis paralel; MAP cenderung menyarankan lebih sedikit faktor bila keduanya "
                "berbeda.",
            ),
            problem=None,
            details={"map": self.table["map"].to_dict(), "step0": self.step0},
        )

    def _pm_report(self, alpha: float = 0.05, checks: bool = True) -> MethodReport:
        sec = Section(
            title=("Average squared partial correlation", "Rata-rata kuadrat korelasi parsial"),
            lines=[
                (
                    f"Smallest after removing {self.n_factors} component(s).",
                    f"Terkecil setelah {self.n_factors} komponen dikeluarkan.",
                )
            ],
            table=self.table.rename_axis(None),
            digits=4,
        )
        return _standalone_report(
            ("the MAP test", "uji MAP"),
            ("Velicer's MAP test", "Uji MAP Velicer"),
            (
                "MAP keeps the number of factors after which only noise is left between the items.",
                "MAP memilih jumlah faktor yang setelahnya hanya derau yang tersisa di antara item.",
            ),
            [sec],
            self.check(),
            self,
        )


def map_test(
    data: Any,
    max_factors: int = 8,
    *,
    columns: list[str] | None = None,
    correlation: str = "pearson",
    missing: str = "pairwise",
) -> MAPResult:
    """Velicer's minimum average partial (MAP) test for the number of factors.

    Parameters
    ----------
    data : DataFrame or array
        Raw answers or a correlation matrix.
    max_factors : int, default 8
        Largest number of components to try (psych's ``n``). At most the
        number of items minus one is used.

    Returns
    -------
    MAPResult
    """
    if not isinstance(max_factors, (int, np.integer)) or max_factors < 1:
        raise ValueError(f"max_factors must be a whole number of at least 1, not {max_factors!r}.")
    inp = _prepare(data, columns=columns, correlation=correlation, missing=missing)
    return _map(core.cor_smooth(inp.r)[0], int(max_factors))


def _map(r: np.ndarray, max_factors: int) -> MAPResult:
    p = r.shape[0]
    n = min(max_factors, p)
    vals, step0 = core.velicer_map(r, n)
    keep = ~np.isnan(vals)
    table = pd.DataFrame({"map": vals[keep]}, index=pd.RangeIndex(1, int(keep.sum()) + 1, name="factors"))
    return MAPResult(table=table, n_factors=int(np.nanargmin(vals)) + 1, step0=step0)


# ---------------------------------------------------------------------------------------------------
# The fitted analysis
# ---------------------------------------------------------------------------------------------------


@dataclass(repr=False)
class EFAResult(_Explains):
    """A fitted exploratory factor analysis with every number and its plain reading.

    Print it (``print(fit)``) for the explanation, or use the attributes.

    Attributes
    ----------
    loadings : DataFrame
        Pattern loadings (item x factor): how strongly each factor drives each
        item. Factor names follow psych (``MR1``, ``MR2``... for minres).
    structure : DataFrame
        Structure loadings: correlations of items with factors (equal to the
        pattern for orthogonal rotations).
    phi : DataFrame or None
        Correlations between factors (oblique rotations only).
    unrotated : DataFrame
        Loadings before rotation.
    communalities : Series
        h2: share of each item's variance explained by the factors.
    uniquenesses : Series
        u2 = 1 - h2: the share left to the item alone.
    complexity : Series
        Hofmann's (1978) complexity: about how many factors each item
        loads on (1 = one factor only).
    variance : DataFrame
        SS loadings, proportion and cumulative proportion of variance per
        factor (psych's ``Vaccounted``).
    fit : dict
        psych's fit statistics: ``objective``, ``chi_square``, ``dof``,
        ``p_value``, ``empirical_chi_square``, ``empirical_p``, ``rmsr``,
        ``crms``, ``tli``, ``rmsea``, ``rmsea_lower``, ``rmsea_upper``,
        ``bic``, ``sabic``, ``ebic``, ``esabic``, ``fit``, ``fit_off``, ``null_chi_square``,
        ``null_dof``, ``null_objective``, ``harmonic_n``.
    residuals : DataFrame
        Observed minus reproduced correlations.
    scores : DataFrame or None
        Factor scores for each person (raw data only).
    score_weights : DataFrame
        Weights that turn standardised answers into factor scores.
    score_adequacy : DataFrame
        Correlation of regression scores with the factors, multiple R
        square and the minimum correlation of possible scores.
    reliability : DataFrame
        Cronbach's alpha of the items that load mainly on each factor.
    parallel : ParallelResult or None
    map : MAPResult
    checks : list of Result
        The plain-language checks.
    """

    variables: list[str]
    n_factors: int
    method: str
    rotation: str
    correlation_type: str
    missing: str
    n_obs: int | None
    correlation: pd.DataFrame
    loadings: pd.DataFrame
    structure: pd.DataFrame
    phi: pd.DataFrame | None
    unrotated: pd.DataFrame
    communalities: pd.Series
    uniquenesses: pd.Series
    complexity: pd.Series
    variance: pd.DataFrame
    eigenvalues: pd.Series
    reduced_eigenvalues: pd.Series
    fit: dict[str, float]
    residuals: pd.DataFrame
    scores: pd.DataFrame | None
    score_method: str | None
    score_weights: pd.DataFrame
    score_adequacy: pd.DataFrame
    reliability: pd.DataFrame
    kmo_value: float
    msa: pd.Series
    bartlett: dict[str, float]
    parallel: ParallelResult | None
    map: MAPResult
    n_factors_chosen_by: str
    converged: bool
    rotation_converged: bool
    iterations: int
    cut: float
    notes: list[Text]
    checks: list[BiResult]
    smoothed: bool = False
    n_rows: int | None = None
    from_matrix: bool = False
    oblimin_phi: pd.DataFrame | None = None

    def __repr__(self) -> str:
        return (
            f"EFAResult(n_factors={self.n_factors}, method={self.method!r}, rotation={self.rotation!r}, "
            f"n_obs={self.n_obs})"
        )

    # -- tables ------------------------------------------------------------------------------------
    @property
    def factor_names(self) -> list[str]:
        return list(self.loadings.columns)

    @property
    def is_oblique(self) -> bool:
        return self.phi is not None

    @property
    def hyperplane(self) -> pd.Series:
        """Number of near-zero loadings (absolute value below .15) per factor (psych's ``hyperplane``)."""
        return (self.loadings.abs() < 0.15).sum(axis=0).rename("hyperplane")

    @property
    def mean_complexity(self) -> float:
        """Mean item complexity (Hofmann, 1978), as psych prints it."""
        return float(self.complexity.mean())

    def main_factor(self) -> pd.Series:
        """The factor on which each item has its largest absolute loading."""
        return self.loadings.abs().idxmax(axis=1)

    def loadings_table(self, cut: float | None = None, sort: bool = True) -> pd.DataFrame:
        """Pattern loadings with h2, u2 and complexity, sorted by factor; loadings below ``cut`` shown as NaN.

        Parameters
        ----------
        cut : float, optional
            Hide loadings whose absolute value is below this (default: the
            ``cut`` given to :func:`efa`, 0.3). Use 0 to show all.
        sort : bool, default True
            Group items by their main factor, strongest first (like
            ``psych::fa.sort``).
        """
        cut = self.cut if cut is None else float(cut)
        tab = self.loadings.copy()
        if sort:
            order = self._sorted_items()
            tab = tab.loc[order]
        shown = tab.where(tab.abs() >= cut)
        shown["h2"] = self.communalities.loc[tab.index]
        shown["u2"] = self.uniquenesses.loc[tab.index]
        shown["com"] = self.complexity.loc[tab.index]
        return shown

    def _sorted_items(self) -> list[str]:
        main = self.main_factor()
        order: list[str] = []
        for f in self.factor_names:
            items = main[main == f].index
            vals = self.loadings.loc[items, f].abs().sort_values(ascending=False)
            order += list(vals.index)
        return order

    def _display_loadings(self, cut: float | None = None) -> pd.DataFrame:
        tab = self.loadings_table(cut=cut)
        out = pd.DataFrame(index=tab.index)
        for c in self.factor_names:
            out[c] = [("" if np.isnan(v) else f"{v:.2f}") for v in tab[c]]
        for c in ("h2", "u2"):
            out[c] = [f"{v:.2f}" for v in tab[c]]
        out["com"] = [f"{v:.1f}" for v in tab["com"]]
        return out

    def fit_table(self) -> pd.DataFrame:
        """psych's fit statistics as a one-column table."""
        rows = {
            "objective (ML fit function)": self.fit["objective"],
            "chi-square (likelihood)": self.fit["chi_square"],
            "df": self.fit["dof"],
            "p-value": self.fit["p_value"],
            "empirical chi-square": self.fit["empirical_chi_square"],
            "empirical p-value": self.fit["empirical_p"],
            "RMSR": self.fit["rmsr"],
            "df-corrected RMSR": self.fit["crms"],
            "TLI": self.fit["tli"],
            "RMSEA": self.fit["rmsea"],
            "RMSEA lower 90%": self.fit["rmsea_lower"],
            "RMSEA upper 90%": self.fit["rmsea_upper"],
            "BIC": self.fit["bic"],
            "sample-size adjusted BIC": self.fit["sabic"],
            "empirical BIC": self.fit["ebic"],
            "fit": self.fit["fit"],
            "fit off diagonal": self.fit["fit_off"],
            "null model chi-square": self.fit["null_chi_square"],
            "null model df": self.fit["null_dof"],
        }
        return pd.DataFrame({"value": rows})

    def scree_table(self) -> pd.DataFrame:
        """Eigenvalues for a scree plot, with the parallel-analysis lines when available."""
        if self.parallel is not None:
            return self.parallel.table.copy()
        return pd.DataFrame(
            {"pc_observed": self.eigenvalues.to_numpy()},
            index=pd.RangeIndex(1, len(self.eigenvalues) + 1, name="number"),
        )

    def items_of(self, factor: str, cut: float | None = None) -> list[str]:
        """Items whose largest loading is on ``factor`` and at least ``cut`` in absolute value."""
        if factor not in self.factor_names:
            raise KeyError(f"No factor called {factor!r}. Factors: {', '.join(self.factor_names)}.")
        cut = self.cut if cut is None else float(cut)
        main = self.main_factor()
        items = [
            i for i in self._sorted_items() if main[i] == factor and abs(self.loadings.loc[i, factor]) >= cut
        ]
        return items

    # -- report ------------------------------------------------------------------------------------
    def _pm_report(self, alpha: float = 0.05, checks: bool = True) -> MethodReport:
        return _build_report(self, checks=checks)

    def write_up(self, language: str | None = None) -> str:
        """A methods-and-results paragraph for a thesis, in English or Bahasa Indonesia."""
        return pick(_write_up(self), language)

    def plot(self, kind: str = "scree", ax: Any = None) -> Any:
        """Draw a standard EFA plot and return the matplotlib Axes.

        Parameters
        ----------
        kind : {"scree", "loadings"}
            ``"scree"``: eigenvalues with the parallel-analysis lines and the
            Kaiser line at 1. ``"loadings"``: a heat map of the sorted
            loadings.
        """
        if kind in ("scree", "parallel"):
            return _scree_axes(
                self.scree_table(), ax=ax, quantile=self.parallel.quantile if self.parallel else None
            )
        if kind in ("loadings", "heatmap"):
            return _loadings_axes(self, ax=ax)
        raise ValueError(f"kind={kind!r} is not a plot here. Choose 'scree' or 'loadings'.")


# ---------------------------------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------------------------------


def _alpha_table(fit_load: pd.DataFrame, inp: _Input, cut: float) -> pd.DataFrame:
    main = fit_load.abs().idxmax(axis=1)
    rows = []
    for f in fit_load.columns:
        items = [i for i in fit_load.index if main[i] == f and abs(fit_load.loc[i, f]) >= cut]
        k = len(items)
        row: dict[str, Any] = {"items": ", ".join(items), "n_items": k, "reversed": ""}
        if k < 2:
            row.update(alpha_std=np.nan, alpha_raw=np.nan)
            rows.append(row)
            continue
        idx = [inp.names.index(i) for i in items]
        sign = np.sign(fit_load.loc[items, f].to_numpy())
        sign[sign == 0] = 1
        row["reversed"] = ", ".join(i for i, s in zip(items, sign, strict=True) if s < 0)
        rr = inp.r[np.ix_(idx, idx)] * np.outer(sign, sign)
        row["alpha_std"] = k / (k - 1) * (1 - k / rr.sum())
        if inp.x is not None:
            sub = pd.DataFrame(inp.x[:, idx])
            cov = sub.cov().to_numpy() * np.outer(sign, sign)
            row["alpha_raw"] = k / (k - 1) * (1 - np.trace(cov) / cov.sum())
        else:
            row["alpha_raw"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows, index=pd.Index(list(fit_load.columns), name="factor"))[
        ["n_items", "alpha_raw", "alpha_std", "items", "reversed"]
    ]


def efa(
    data: Any,
    n_factors: int | None = None,
    *,
    method: str = "minres",
    rotation: str | None = "oblimin",
    n_obs: int | None = None,
    correlation: str = "pearson",
    missing: str = "pairwise",
    scores: str | None = "regression",
    columns: list[str] | None = None,
    cut: float = 0.3,
    n_iter: int = 20,
    seed: int | None = 1,
    max_iter: int = 50,
) -> EFAResult:
    """Exploratory factor analysis with plain-language checks, matching R ``psych::fa``.

    Parameters
    ----------
    data : DataFrame or array
        Raw answers (one column per item, one row per person) or a
        correlation (or covariance) matrix. With a matrix, give ``n_obs``.
    n_factors : int, optional
        Number of factors. ``None`` (default) uses parallel analysis (the
        factor solution of :func:`parallel_analysis`).
    method : {"minres", "uls", "ml", "pa"}, default "minres"
        How factors are extracted: minimum residual (psych's default),
        unweighted least squares (gives the same solution as minres),
        maximum likelihood, or iterated principal axis factoring.
    rotation : str, default "oblimin"
        ``"oblimin"`` (= ``"quartimin"``), ``"promax"``, ``"geomin"``
        (= ``"geominQ"``) are oblique (factors may correlate);
        ``"varimax"``, ``"quartimax"``, ``"geominT"`` are orthogonal;
        ``"none"`` (or None) keeps the unrotated solution.
    n_obs : int, optional
        Number of people, needed for the chi-square, RMSEA, TLI, BIC and
        parallel analysis when a matrix is given.
    correlation : {"pearson", "spearman"}, default "pearson"
    missing : {"pairwise", "listwise"}, default "pairwise"
        Pairwise uses every answer (psych's default); listwise keeps only
        people who answered every item.
    scores : {"regression", "bartlett", "tenberge"} or None, default "regression"
        Factor score method (psych's ``factor.scores``). Scores need raw data.
    columns : list of str, optional
        The item columns to use, when the data has other columns too.
    cut : float, default 0.3
        Loadings smaller than this are hidden in the printed table and an
        item needs at least this to count towards a factor.
    n_iter : int, default 20
        Random data sets for the parallel analysis.
    seed : int or None, default 1
        Seed for the parallel analysis.
    max_iter : int, default 50
        Iterations for principal axis factoring (psych's ``max.iter``).

    Returns
    -------
    EFAResult

    Raises
    ------
    ValueError
        For unknown options, too few items, too many factors, non-numeric
        columns or a correlation that cannot be computed.
    KeyError
        When a name in ``columns`` is not in the data.
    """
    method = _check_choice(str(method).lower(), METHODS, "method")
    rot = _normalise_rotation(rotation)
    score_method = None if scores is None else _check_choice(str(scores).lower(), SCORES, "scores")
    if not 0 <= cut < 1:
        raise ValueError(f"cut must be between 0 and 1, for example 0.3, not {cut!r}.")
    if not isinstance(n_iter, (int, np.integer)) or n_iter < 1:
        raise ValueError(f"n_iter must be a whole number of at least 1, not {n_iter!r}.")
    inp = _prepare(data, columns=columns, correlation=correlation, missing=missing, n_obs=n_obs)
    p = len(inp.names)
    max_k = _max_factors(p)
    if n_factors is not None:
        if not isinstance(n_factors, (int, np.integer)) or isinstance(n_factors, bool) or n_factors < 1:
            raise ValueError(f"n_factors must be a whole number of at least 1, not {n_factors!r}.")
        if n_factors > max_k:
            raise ValueError(
                f"{n_factors} factors are too many for {p} items: the model would have negative degrees of "
                f"freedom. Use at most {max_k}."
            )
    notes = list(inp.notes)
    parallel = None
    if inp.n_obs is not None:
        parallel = _parallel(
            inp,
            n_iter=int(n_iter),
            seed=seed,
            quantile=0.95,
            method=method,
            resample=False,
            correlation=correlation,
            missing=missing,
        )
    r_pd, not_pd = core.cor_smooth(inp.r)
    if not_pd:
        notes.append(
            (
                "The correlation matrix is not positive definite (common with pairwise deletion); KMO, the MAP "
                "test and the fit statistics use a smoothed copy (as psych::cor.smooth).",
                "Matriks korelasi tidak definit positif (sering terjadi pada penghapusan pairwise); KMO, uji MAP "
                "dan statistik kecocokan memakai salinan yang dihaluskan (seperti psych::cor.smooth).",
            )
        )
    mapres = _map(r_pd, 8)
    if n_factors is None:
        if parallel is None:
            raise ValueError(
                "With a correlation matrix, give n_obs= (the number of people) so parallel analysis can choose "
                "the number of factors, or give n_factors= yourself."
            )
        k = parallel.n_factors
        chosen_by = "parallel"
        if k < 1:
            k = 1
            notes.append(
                (
                    "Parallel analysis found no factor above random data; one factor was fitted.",
                    "Analisis paralel tidak menemukan faktor di atas data acak; satu faktor dipasang.",
                )
            )
        if k > max_k:
            k = max_k
        n_factors = int(k)
    else:
        n_factors = int(n_factors)
        chosen_by = "user"
    ex = core.extract(inp.r, n_factors, method, max_iter=max_iter)
    rt = core.rotate(ex.loadings, rot if n_factors > 1 else "none")
    load, phi, order = core.order_and_sign(rt.loadings, rt.phi)
    prefix = _PREFIX[method]
    # psych names factors by their order before rotation, then sorts them (so MR2 can come first).
    fnames = [f"{prefix}{i + 1}" for i in order]
    names = inp.names
    st = core.fit_stats(inp.r, load, phi, inp.n_obs, inp.np_obs, alpha=0.1)
    model = ex.loadings @ ex.loadings.T
    h2 = np.diag(model)
    u2 = np.diag(inp.r - model)
    ss = (load**2).sum(axis=0) if phi is None else np.diag(phi @ load.T @ load)
    vtotal = float((h2 + u2).sum())
    variance = pd.DataFrame(
        [ss, ss / vtotal, np.cumsum(ss / vtotal), ss / ss.sum(), np.cumsum(ss / ss.sum())],
        index=[
            "SS loadings",
            "Proportion Var",
            "Cumulative Var",
            "Proportion Explained",
            "Cumulative Proportion",
        ],
        columns=fnames,
    )
    loadings_df = pd.DataFrame(load, index=names, columns=fnames)
    phi_df = None if phi is None else pd.DataFrame(phi, index=fnames, columns=fnames)
    struct = load if phi is None else load @ phi
    r2 = np.asarray(st["R2"], dtype=float)
    adequacy = pd.DataFrame(
        {
            "correlation_of_scores": np.sqrt(np.clip(r2, 0, None)),
            "multiple_R2": r2,
            "minimum_correlation": 2 * r2 - 1,
        },
        index=fnames,
    )
    weights_method = score_method or "regression"
    w = core.score_weights(inp.r, load, phi, weights_method)
    score_df = None
    if score_method is not None and inp.x is not None:
        z = core.scale_columns(inp.x)
        score_df = pd.DataFrame(z @ w, columns=fnames)
        if inp.frame is not None and missing == "pairwise":
            score_df.index = inp.frame.index
    elif score_method is not None:
        notes.append(
            (
                "Factor scores need the raw answers; a correlation matrix was given, so no scores were made.",
                "Skor faktor membutuhkan jawaban mentah; yang diberikan matriks korelasi, jadi skor tidak dibuat.",
            )
        )
    oblimin_phi = None
    if n_factors > 1 and phi is None:
        ob = core.rotate(ex.loadings, "oblimin")
        _l, ob_phi, _o = core.order_and_sign(ob.loadings, ob.phi)
        oblimin_phi = pd.DataFrame(ob_phi)
    fit = {
        "objective": float(st["objective"]),
        "chi_square": float(st["STATISTIC"]),
        "dof": float(st["dof"]),
        "p_value": float(st["PVAL"]),
        "empirical_chi_square": float(st["chi"]),
        "empirical_p": float(st["EPVAL"]),
        "rmsr": float(st["rms"]),
        "crms": float(st["crms"]),
        "tli": float(st["TLI"]),
        "rmsea": float(st["RMSEA"][0]),
        "rmsea_lower": float(st["RMSEA"][1]),
        "rmsea_upper": float(st["RMSEA"][2]),
        "bic": float(st["BIC"]),
        "sabic": float(st["SABIC"]),
        "ebic": float(st["EBIC"]),
        "esabic": float(st["ESABIC"]),
        "fit": float(st["fit"]),
        "fit_off": float(st["fit_off"]),
        "null_chi_square": float(st["null_chisq"]),
        "null_dof": float(st["null_dof"]),
        "null_objective": float(st["null_model"]),
        "harmonic_n": float(st["nh"]),
    }
    bart = {"chisq": np.nan, "df": p * (p - 1) / 2, "p_value": np.nan}
    if inp.n_obs is not None:
        b = core.bartlett(r_pd, inp.n_obs)
        bart = {"chisq": b[0], "df": b[1], "p_value": b[2]}
    kmo_value, msa_arr = core.kmo(r_pd)
    result = EFAResult(
        variables=names,
        n_factors=n_factors,
        method=method,
        rotation=rot if n_factors > 1 else "none",
        correlation_type=correlation if not inp.from_matrix else "given matrix",
        missing=missing,
        n_obs=inp.n_obs,
        correlation=pd.DataFrame(inp.r, index=names, columns=names),
        loadings=loadings_df,
        structure=pd.DataFrame(struct, index=names, columns=fnames),
        phi=phi_df,
        unrotated=pd.DataFrame(
            ex.loadings, index=names, columns=[f"{prefix}{i + 1}" for i in range(n_factors)]
        ),
        communalities=pd.Series(h2, index=names, name="h2"),
        uniquenesses=pd.Series(u2, index=names, name="u2"),
        complexity=pd.Series(st["complexity"], index=names, name="com"),
        variance=variance,
        eigenvalues=pd.Series(core.eigh_desc(inp.r)[0], index=range(1, p + 1), name="eigenvalue"),
        reduced_eigenvalues=pd.Series(ex.values, index=range(1, p + 1), name="reduced eigenvalue"),
        fit=fit,
        residuals=pd.DataFrame(st["residual"], index=names, columns=names),
        scores=score_df,
        score_method=score_method if score_df is not None else None,
        score_weights=pd.DataFrame(w, index=names, columns=fnames),
        score_adequacy=adequacy,
        reliability=_alpha_table(loadings_df, inp, max(cut, 1e-12)),
        kmo_value=float(kmo_value),
        msa=pd.Series(msa_arr, index=names, name="MSA"),
        bartlett=bart,
        parallel=parallel,
        map=mapres,
        n_factors_chosen_by=chosen_by,
        converged=ex.converged,
        rotation_converged=rt.converged,
        iterations=ex.iterations,
        cut=float(cut),
        notes=notes,
        checks=[],
        smoothed=bool(st["smoothed"]),
        n_rows=inp.n_rows,
        from_matrix=inp.from_matrix,
        oblimin_phi=oblimin_phi,
    )
    result.checks = _checks(result, inp, r_pd)
    return result


from ._efa_text import _build_report, _checks, _loadings_axes, _scree_axes, _write_up  # noqa: E402

register_advice("efa", list(CHECK_KEYS), lambda results, ctx: _advise_efa(results, ctx))


def _advise_efa(results: list[Any], ctx: Any) -> Any:
    from ._efa_text import advise_efa

    return advise_efa(results, ctx)
