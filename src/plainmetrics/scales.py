"""Scale reliability: do the items of a questionnaire scale measure one thing consistently?

A scale (for example five questions about job satisfaction, each answered
1 to 5) is reliable when its items move together, so the scale score is not
mostly noise. This module gives every measure students meet in theses and
in SmartPLS output:

- Cronbach's alpha (raw and standardized), with a confidence interval and
  "alpha if item deleted";
- McDonald's omega (the reliability of the summed or averaged score);
- composite reliability, rho_C (Joreskog's rho), from standardized loadings;
- rho_A (Dijkstra and Henseler's consistent reliability);
- average variance extracted (AVE) and the loading of every item;
- HTMT (heterotrait-monotrait ratio) between scales, for discriminant validity.

The number functions at the bottom (``alpha_value``, ``rho_a_value``...)
work on correlation matrices, weights and loadings, so other parts of
plainmetrics (and your own code, such as a PLS-SEM model) can reuse them.

References are listed in each function and in the docs. Values are checked
against R (psych 2.4, lavaan 0.6, semTools 0.5) in the tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats

from . import _config
from ._msgresult import M, MsgResult, make_result
from ._result import Report, Result, format_number

__all__ = [
    "reliability",
    "cronbach_alpha",
    "omega",
    "composite_reliability",
    "rho_a",
    "ave",
    "htmt",
    "ReliabilityReport",
    "alpha_value",
    "standardized_alpha_value",
    "rho_c_value",
    "rho_a_value",
    "ave_value",
    "omega_value",
    "htmt_value",
    "one_factor_loadings",
]

#: Hair, Hult, Ringle & Sarstedt (2022), A Primer on PLS-SEM, ch. 4.
GOOD = 0.70
LOW = 0.60
TOO_HIGH = 0.95
AVE_OK = 0.50
LOADING_OK = 0.708
LOADING_DROP = 0.40

SOURCES: dict[str, str] = {
    "cronbach": "Cronbach, L. J. (1951). Coefficient alpha and the internal structure of tests. Psychometrika, 16(3), 297-334.",
    "feldt": (
        "Feldt, L. S., Woodruff, D. J., & Salih, F. A. (1987). Statistical inference for coefficient alpha. "
        "Applied Psychological Measurement, 11(1), 93-103."
    ),
    "nunnally": "Nunnally, J. C., & Bernstein, I. H. (1994). Psychometric Theory (3rd ed.). McGraw-Hill.",
    "mcdonald": "McDonald, R. P. (1999). Test Theory: A Unified Treatment. Lawrence Erlbaum.",
    "joreskog": (
        "Joreskog, K. G. (1971). Statistical analysis of sets of congeneric tests. Psychometrika, 36(2), 109-133."
    ),
    "dijkstra_henseler": (
        "Dijkstra, T. K., & Henseler, J. (2015). Consistent partial least squares path modeling. MIS Quarterly, "
        "39(2), 297-316."
    ),
    "fornell_larcker": (
        "Fornell, C., & Larcker, D. F. (1981). Evaluating structural equation models with unobservable variables "
        "and measurement error. Journal of Marketing Research, 18(1), 39-50."
    ),
    "hair_pls": (
        "Hair, J. F., Hult, G. T. M., Ringle, C. M., & Sarstedt, M. (2022). A Primer on Partial Least Squares "
        "Structural Equation Modeling (PLS-SEM) (3rd ed.). Sage."
    ),
    "henseler_htmt": (
        "Henseler, J., Ringle, C. M., & Sarstedt, M. (2015). A new criterion for assessing discriminant validity "
        "in variance-based structural equation modeling. Journal of the Academy of Marketing Science, 43(1), "
        "115-135."
    ),
    "roemer": (
        "Roemer, E., Schuberth, F., & Henseler, J. (2021). HTMT2: An improved criterion for assessing "
        "discriminant validity in structural equation modeling. Industrial Management & Data Systems, 121(12), "
        "2637-2650."
    ),
    "mcneish": (
        "McNeish, D. (2018). Thanks coefficient alpha, we'll take it from here. Psychological Methods, 23(3), "
        "412-433."
    ),
    "hayes_coutts": (
        "Hayes, A. F., & Coutts, J. J. (2020). Use omega rather than Cronbach's alpha for estimating "
        "reliability. But... Communication Methods and Measures, 14(1), 1-24."
    ),
}


# ---------------------------------------------------------------------------------------------------
# Number functions (reusable)
# ---------------------------------------------------------------------------------------------------


def alpha_value(cov: np.ndarray) -> float:
    """Cronbach's alpha from a covariance matrix: k/(k-1) * (1 - sum of item variances / total variance)."""
    cov = np.asarray(cov, dtype=float)
    k = cov.shape[0]
    if k < 2:
        return float("nan")
    total = cov.sum()
    return float(k / (k - 1) * (1.0 - np.trace(cov) / total))


def standardized_alpha_value(corr: np.ndarray) -> float:
    """Standardized alpha from a correlation matrix: k * mean r / (1 + (k - 1) * mean r)."""
    corr = np.asarray(corr, dtype=float)
    k = corr.shape[0]
    if k < 2:
        return float("nan")
    rbar = (corr.sum() - k) / (k * (k - 1))
    return float(k * rbar / (1 + (k - 1) * rbar))


def rho_c_value(loadings) -> float:
    """Composite reliability (rho_C, Joreskog's rho) from standardized loadings.

    (sum of loadings)^2 / ((sum of loadings)^2 + sum of (1 - loading^2)).
    """
    lam = np.asarray(loadings, dtype=float)
    s = lam.sum() ** 2
    return float(s / (s + np.sum(1.0 - lam**2)))


def ave_value(loadings) -> float:
    """Average variance extracted: the mean of the squared standardized loadings (Fornell & Larcker, 1981)."""
    lam = np.asarray(loadings, dtype=float)
    return float(np.mean(lam**2))


def omega_value(loadings, uniquenesses) -> float:
    """McDonald's omega from unstandardized loadings and error variances."""
    lam = np.asarray(loadings, dtype=float)
    theta = np.asarray(uniquenesses, dtype=float)
    s = lam.sum() ** 2
    return float(s / (s + theta.sum()))


def rho_a_value(corr: np.ndarray, weights) -> float:
    """Dijkstra and Henseler's (2015) rho_A from the items' correlation matrix and the outer weights.

    The weights are scaled first so the weighted sum has variance 1, as in PLS-SEM:
    rho_A = (w'w)^2 * w'(S - diag S)w / w'(ww' - diag(ww'))w.
    A scale with one item has rho_A = 1.
    """
    S = np.asarray(corr, dtype=float)
    w = np.asarray(weights, dtype=float).reshape(-1)
    if w.size == 1:
        return 1.0
    w = w / np.sqrt(w @ S @ w)
    ww = np.outer(w, w)
    numer = w @ (S - np.diag(np.diag(S))) @ w
    denom = w @ (ww - np.diag(np.diag(ww))) @ w
    return float((w @ w) ** 2 * numer / denom)


def htmt_value(corr: np.ndarray, block_a: list[int], block_b: list[int], *, kind: str = "htmt") -> float:
    """Heterotrait-monotrait ratio between two blocks of items (indexes into ``corr``).

    ``kind="htmt"`` uses arithmetic means (Henseler et al., 2015); ``kind="htmt2"`` uses geometric means
    (Roemer et al., 2021). Correlations are taken as absolute values, as in SmartPLS and semTools.
    """
    R = np.abs(np.asarray(corr, dtype=float))
    het = R[np.ix_(block_a, block_b)].ravel()

    def mono(block):
        sub = R[np.ix_(block, block)]
        iu = np.triu_indices(len(block), 1)
        return sub[iu]

    ma, mb = mono(block_a), mono(block_b)
    if kind == "htmt2":
        gm = lambda v: float(np.exp(np.mean(np.log(v))))  # noqa: E731
        if len(block_a) < 2 or len(block_b) < 2:
            return float("nan")
        return gm(het) / np.sqrt(gm(ma) * gm(mb))
    if len(block_a) < 2 or len(block_b) < 2:
        return float("nan")
    return float(het.mean() / np.sqrt(ma.mean() * mb.mean()))


def one_factor_loadings(corr: np.ndarray) -> tuple[np.ndarray, bool]:
    """Standardized loadings of a one-factor model fitted by maximum likelihood to a correlation matrix.

    This is the factor model behind omega and composite reliability (a congeneric CFA). With two items the
    model is not identified, so both loadings are set to sqrt(r) (equal loadings). Returns the loadings and
    whether a loading hit the boundary of 1 (a Heywood case).
    """
    R = np.asarray(corr, dtype=float)
    k = R.shape[0]
    if k == 2:
        r = max(R[0, 1], 1e-12)
        lam = np.sqrt([r, r])
        return lam, False
    vals, vecs = np.linalg.eigh(R)
    start = vecs[:, -1] * np.sqrt(max(vals[-1], 1e-6))
    if start.sum() < 0:
        start = -start
    start = np.clip(start, -0.95, 0.95)
    psi0 = np.clip(1 - start**2, 0.05, 1)
    x0 = np.concatenate([start, np.log(psi0)])
    _, logdet_r = np.linalg.slogdet(R)

    def fun(x):
        lam = x[:k]
        psi = np.exp(x[k:])
        sigma = np.outer(lam, lam) + np.diag(psi)
        sign, logdet = np.linalg.slogdet(sigma)
        if sign <= 0:
            return 1e10, np.zeros_like(x)
        inv = np.linalg.inv(sigma)
        f = logdet + np.trace(R @ inv) - logdet_r - k
        g_sigma = inv - inv @ R @ inv
        grad_lam = 2 * g_sigma @ lam
        grad_phi = np.diag(g_sigma) * psi
        return f, np.concatenate([grad_lam, grad_phi])

    bounds = [(-1.5, 1.5)] * k + [(np.log(1e-6), np.log(10.0))] * k
    res = optimize.minimize(
        fun,
        x0,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 2000, "gtol": 1e-10, "ftol": 1e-14},
    )
    lam = res.x[:k]
    psi = np.exp(res.x[k:])
    # Standardize by the fitted variances (ML reproduces the diagonal, so these are close to 1).
    lam = lam / np.sqrt(lam**2 + psi)
    if lam.sum() < 0:
        lam = -lam
    heywood = bool(np.any(psi < 1e-4))
    return lam, heywood


# ---------------------------------------------------------------------------------------------------
# Preparing the items
# ---------------------------------------------------------------------------------------------------


def _items_frame(items, name: str = "items") -> pd.DataFrame:
    if isinstance(items, pd.Series):
        raise TypeError("A scale needs several items: pass a DataFrame with one column per item.")
    df = pd.DataFrame(items)
    bad = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if bad:
        raise TypeError(
            f"Items must be numbers (for example answers coded 1 to 5). Not numeric: {bad}. "
            "Code text answers as numbers first."
        )
    df = df.astype(float)
    if df.shape[1] < 2:
        raise ValueError(f"Reliability needs at least two items in {name}; got {df.shape[1]}.")
    return df


def _complete(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    full = df.dropna()
    dropped = len(df) - len(full)
    if len(full) < 3:
        raise ValueError("Too few complete rows (fewer than 3) to estimate reliability.")
    const = [c for c in full.columns if full[c].std(ddof=1) == 0]
    if const:
        raise ValueError(
            f"These items have the same answer in every row, so they carry no information: {const}."
        )
    return full, dropped


def _reverse(df: pd.DataFrame, reverse, scale_range) -> pd.DataFrame:
    if not reverse:
        return df
    reverse = [reverse] if isinstance(reverse, str) else list(reverse)
    missing = [c for c in reverse if c not in df.columns]
    if missing:
        raise KeyError(f"reverse= names items that are not in the scale: {missing}.")
    if scale_range is None:
        lo = float(np.nanmin(df.to_numpy()))
        hi = float(np.nanmax(df.to_numpy()))
    else:
        lo, hi = (float(v) for v in scale_range)
    out = df.copy()
    for c in reverse:
        out[c] = lo + hi - out[c]
    return out


# ---------------------------------------------------------------------------------------------------
# Single measures
# ---------------------------------------------------------------------------------------------------


@dataclass
class _Scale:
    name: str
    data: pd.DataFrame
    dropped: int
    cov: np.ndarray
    corr: np.ndarray
    loadings: np.ndarray
    heywood: bool

    @property
    def k(self) -> int:
        return self.data.shape[1]

    @property
    def n(self) -> int:
        return self.data.shape[0]

    @property
    def items(self) -> list[str]:
        return [str(c) for c in self.data.columns]

    @property
    def against(self) -> list[str]:
        """Items that run against the rest of the scale (a negative loading on the shared factor)."""
        if self.k == 2:
            return [self.items[1]] if self.corr[0, 1] < 0 else []
        return [item for item, lam in zip(self.items, self.loadings, strict=True) if lam < 0]


def _scale(items, name: str = "scale", reverse=None, scale_range=None) -> _Scale:
    df = _reverse(_items_frame(items, name), reverse, scale_range)
    full, dropped = _complete(df)
    cov = np.cov(full.to_numpy(), rowvar=False, ddof=1)
    corr = np.corrcoef(full.to_numpy(), rowvar=False)
    lam, heywood = one_factor_loadings(corr)
    return _Scale(name, full, dropped, cov, corr, lam, heywood)


def _band(value: float) -> str:
    if value != value:
        return "unknown"
    if value > TOO_HIGH:
        return "too_high"
    if value >= GOOD:
        return "good"
    if value >= LOW:
        return "low"
    return "poor"


_BAND_PROBLEM = {"good": False, "too_high": True, "low": None, "poor": True, "unknown": None}


def _band_verdict(label_en: str, label_id: str, value: float, band: str):
    v = format_number(value)
    if band == "good":
        return M(
            "{le} = {v}: the items hang together well (0.70 or more is the usual standard).",
            "{li} = {v}: item-itemnya kompak (standar umumnya 0,70 atau lebih).",
            le=label_en,
            li=label_id,
            v=v,
        )
    if band == "too_high":
        return M(
            "{le} = {v}: above 0.95, so some items may ask the same thing twice.",
            "{li} = {v}: di atas 0,95, jadi beberapa item mungkin menanyakan hal yang sama dua kali.",
            le=label_en,
            li=label_id,
            v=v,
        )
    if band == "low":
        return M(
            "{le} = {v}: between 0.60 and 0.70, acceptable only in early, exploratory research.",
            "{li} = {v}: antara 0,60 dan 0,70, hanya bisa diterima pada penelitian awal yang bersifat eksploratif.",
            le=label_en,
            li=label_id,
            v=v,
        )
    return M(
        "{le} = {v}: below 0.60, so the scale score is mostly noise.",
        "{li} = {v}: di bawah 0,60, jadi skor skala ini sebagian besar berisi gangguan (noise).",
        le=label_en,
        li=label_id,
        v=v,
    )


_MEANING = {
    "good": M(
        "People who score high on one item tend to score high on the others, so adding or averaging the items "
        "gives a score you can use.",
        "Responden yang tinggi di satu item cenderung tinggi juga di item lain, jadi skor jumlah atau rata-rata "
        "item bisa dipakai.",
    ),
    "too_high": M(
        "Very high reliability often means items are near copies of each other (for example the same question "
        "reworded). The scale is longer than it needs to be and may cover the idea too narrowly.",
        "Reliabilitas yang sangat tinggi sering berarti item-itemnya hampir kembar (misalnya pertanyaan yang sama "
        "dengan kata berbeda). Skala jadi lebih panjang dari perlu dan bisa mencakup konsep terlalu sempit.",
    ),
    "low": M(
        "The items agree only partly. Results that use this score will be weaker than the true relationship, "
        "because noise hides part of it.",
        "Item-item hanya sebagian sejalan. Hasil yang memakai skor ini akan lebih lemah daripada hubungan "
        "sebenarnya, karena gangguan menutupi sebagian hubungan itu.",
    ),
    "poor": M(
        "The items do not move together, so they may measure different things, or some may be coded the "
        "wrong way round.",
        "Item-item tidak bergerak bersama, jadi mungkin mengukur hal yang berbeda, atau ada item yang arah "
        "kodenya terbalik.",
    ),
    "unknown": M("The value could not be computed.", "Nilainya tidak bisa dihitung."),
}

_NEXT = {
    "good": M(
        "Report the value with the scale. Check AVE and the item loadings too (pm.reliability shows all of them).",
        "Laporkan nilainya bersama skala. Periksa juga AVE dan loading tiap item (pm.reliability menampilkan "
        "semuanya).",
    ),
    "too_high": M(
        "Look for items that repeat each other and consider dropping one of each pair, if the content still "
        "covers the idea.",
        "Cari item yang saling mengulang dan pertimbangkan membuang salah satu dari tiap pasangan, asalkan isi "
        "konsepnya tetap tercakup.",
    ),
    "low": M(
        "Look at 'alpha if item deleted' and the loadings for a weak item, check for items that need "
        "reverse-coding, and say in your thesis that the scale is only moderately reliable.",
        "Lihat 'alpha jika item dihapus' dan loading untuk mencari item yang lemah, periksa item yang perlu "
        "dibalik kodenya, dan sebutkan di skripsi bahwa reliabilitas skala ini sedang saja.",
    ),
    "poor": M(
        "First check for items that should be reverse-coded (pm.reliability(..., reverse=[...])). Then drop "
        "the weakest items or treat the items as separate measures.",
        "Pertama periksa item yang perlu dibalik kodenya (pm.reliability(..., reverse=[...])). Lalu buang item "
        "yang paling lemah, atau perlakukan item sebagai ukuran terpisah.",
    ),
    "unknown": M("Check the items for errors.", "Periksa item-itemnya."),
}


def _reverse_msg(items: list[str]):
    from ._advice_core import and_list

    return M(
        "These items move against the rest of the scale: {items}. If they are negatively worded, reverse-code them "
        "with reverse={codes} and run it again; until then the scale score mixes opposite directions.",
        "Item berikut bergerak berlawanan dengan item lain: {items}. Jika kalimatnya negatif, balik kodenya dengan "
        "reverse={codes} lalu jalankan lagi; sebelum itu skor skala mencampur arah yang berlawanan.",
        items=and_list(items),
        codes=repr(items),
    )


def _measure_result(
    key: str, name: Any, checks: Any, label_en: str, label_id: str, value: float, sc: _Scale, extra=None
) -> MsgResult:
    band = _band(value)
    details: dict[str, Any] = {"scale": sc.name, "items": sc.items, "n": sc.n, "band": band}
    if sc.dropped:
        details["rows_dropped"] = sc.dropped
    if extra:
        details.update(extra)
    against = sc.against
    details["negative_items"] = against
    if against:
        return make_result(
            key=key,
            name=name,
            checks=checks,
            verdict=_band_verdict(label_en, label_id, value, band),
            meaning=M(
                "At least one item runs the opposite way to the others, so this value does not describe the "
                "scale as it will be scored.",
                "Setidaknya satu item berlawanan arah dengan item lain, jadi nilai ini belum menggambarkan skala "
                "seperti yang akan diskor.",
            ),
            next_step=_reverse_msg(against),
            statistic=value,
            problem=True,
            statistic_name=label_en,
            outcome="reversed",
            details=details,
        )
    return make_result(
        key=key,
        name=name,
        checks=checks,
        verdict=_band_verdict(label_en, label_id, value, band),
        meaning=_MEANING[band],
        next_step=_NEXT[band],
        statistic=value,
        problem=_BAND_PROBLEM[band],
        statistic_name=label_en,
        outcome=band,
        details=details,
    )


def _scale_label(sc: _Scale) -> tuple[str, str]:
    return (f" ({sc.name})", f" ({sc.name})") if sc.name not in ("scale", "items") else ("", "")


def cronbach_alpha(
    items, *, ci: float = 0.95, reverse=None, scale_range=None, name: str = "scale"
) -> MsgResult:
    """Cronbach's alpha (Cronbach, 1951), with a Feldt confidence interval and alpha if item deleted.

    Parameters
    ----------
    items : DataFrame
        One column per item, one row per person.
    ci : float, default 0.95
        Confidence level of the interval (Feldt, Woodruff & Salih, 1987), as in R's psych::alpha.
    reverse : list of str, optional
        Items to reverse-code before computing (for negatively worded questions).
    scale_range : (min, max), optional
        The answer range used to reverse items, for example (1, 5). By default the lowest and highest
        answer seen.
    name : str
        A name for the scale, shown in the output.

    Returns
    -------
    Result
        ``statistic`` is raw alpha. ``details`` holds ``standardized``, ``ci``, ``if_deleted``
        (alpha without each item) and ``item_total`` (corrected item-total correlations).
    """
    sc = _scale(items, name, reverse, scale_range)
    return _alpha_result(sc, ci)


def _alpha_parts(sc: _Scale, ci: float) -> dict[str, Any]:
    a = alpha_value(sc.cov)
    std = standardized_alpha_value(sc.corr)
    n, k = sc.n, sc.k
    lo_q = (1 - ci) / 2
    df1, df2 = n - 1, (n - 1) * (k - 1)
    lower = 1 - (1 - a) * stats.f.ppf(1 - lo_q, df1, df2)
    upper = 1 - (1 - a) * stats.f.ppf(lo_q, df1, df2)
    if_deleted = {}
    item_total = {}
    X = sc.data.to_numpy()
    for j, item in enumerate(sc.items):
        keep = [i for i in range(k) if i != j]
        if len(keep) >= 2:
            if_deleted[item] = alpha_value(sc.cov[np.ix_(keep, keep)])
        else:
            if_deleted[item] = float("nan")
        rest = X[:, keep].sum(axis=1)
        item_total[item] = float(np.corrcoef(X[:, j], rest)[0, 1])
    return {
        "alpha": a,
        "standardized": std,
        "ci": (float(lower), float(upper)),
        "ci_level": ci,
        "if_deleted": if_deleted,
        "item_total": item_total,
        "negative_items": [i for i, r in item_total.items() if r < 0],
    }


def _alpha_result(sc: _Scale, ci: float) -> MsgResult:
    parts = _alpha_parts(sc, ci)
    se, _ = _scale_label(sc)
    res = _measure_result(
        "cronbach_alpha",
        M("Cronbach's alpha{s}", "Alpha Cronbach{s}", s=se),
        M(
            "Whether the items of a scale move together. Alpha runs from 0 to 1; 0.70 or more is the usual "
            "standard (Nunnally & Bernstein, 1994). It assumes every item measures the idea equally well.",
            "Apakah item-item dalam satu skala bergerak bersama. Alpha berkisar 0 sampai 1; standar umumnya "
            "0,70 atau lebih (Nunnally & Bernstein, 1994). Alpha menganggap setiap item mengukur konsep sama "
            "baiknya.",
        ),
        "alpha",
        "alpha",
        parts["alpha"],
        sc,
        extra={k: v for k, v in parts.items() if k != "alpha"},
    )
    return res


def omega(items, *, reverse=None, scale_range=None, name: str = "scale") -> MsgResult:
    """McDonald's omega: the reliability of the summed (or averaged) scale score.

    Fits a one-factor model by maximum likelihood (a congeneric CFA, as lavaan's ``cfa()``), then
    omega = (sum of loadings)^2 / ((sum of loadings)^2 + sum of error variances) with unstandardized
    loadings (McDonald, 1999). Unlike alpha, it does not assume every item measures the idea equally well.
    """
    sc = _scale(items, name, reverse, scale_range)
    return _omega_result(sc)


def _omega_parts(sc: _Scale) -> dict[str, Any]:
    sd = np.sqrt(np.diag(sc.cov))
    lam_u = sc.loadings * sd
    theta = (1 - sc.loadings**2) * sd**2
    return {
        "omega": omega_value(lam_u, theta),
        "loadings": dict(zip(sc.items, sc.loadings.tolist(), strict=True)),
    }


def _omega_result(sc: _Scale) -> MsgResult:
    parts = _omega_parts(sc)
    se, _ = _scale_label(sc)
    return _measure_result(
        "omega",
        M("McDonald's omega{s}", "Omega McDonald{s}", s=se),
        M(
            "How reliable the summed or averaged scale score is, from a one-factor model. Unlike alpha, omega "
            "lets each item measure the idea with its own strength (McDonald, 1999).",
            "Seberapa reliabel skor jumlah atau rata-rata skala, dari model satu faktor. Berbeda dengan alpha, "
            "omega membiarkan setiap item mengukur konsep dengan kekuatannya sendiri (McDonald, 1999).",
        ),
        "omega",
        "omega",
        parts["omega"],
        sc,
        extra={"loadings": parts["loadings"], "heywood": sc.heywood},
    )


def composite_reliability(items, *, reverse=None, scale_range=None, name: str = "scale") -> MsgResult:
    """Composite reliability rho_C (Joreskog, 1971; Fornell & Larcker, 1981) from standardized loadings.

    Standardized loadings come from a one-factor maximum-likelihood model. In SmartPLS the loadings come from
    the PLS model instead, which gives somewhat higher values.
    """
    sc = _scale(items, name, reverse, scale_range)
    return _rho_c_result(sc)


def _rho_c_result(sc: _Scale) -> MsgResult:
    se, _ = _scale_label(sc)
    return _measure_result(
        "rho_c",
        M("Composite reliability rho_C{s}", "Reliabilitas komposit rho_C{s}", s=se),
        M(
            "How reliable the scale is when each item is weighted by its loading (Joreskog's rho). The usual "
            "standard is 0.70 to 0.95 (Hair et al., 2022).",
            "Seberapa reliabel skala bila tiap item diberi bobot sesuai loading-nya (rho Joreskog). Standarnya "
            "0,70 sampai 0,95 (Hair dkk., 2022).",
        ),
        "rho_C",
        "rho_C",
        rho_c_value(sc.loadings),
        sc,
        extra={"loadings": dict(zip(sc.items, sc.loadings.tolist(), strict=True))},
    )


def rho_a(items, *, weights=None, reverse=None, scale_range=None, name: str = "scale") -> MsgResult:
    """rho_A, the consistent reliability of Dijkstra and Henseler (2015), which SmartPLS reports.

    Parameters
    ----------
    weights : sequence of float, optional
        Outer weights from a PLS-SEM model, in item order. SmartPLS computes rho_A with the weights of the
        whole PLS model. When no weights are given, the weights of the scale on its own are used (PLS Mode A
        with one block, which settles on the first principal component), so the value can differ a little
        from SmartPLS.
    """
    sc = _scale(items, name, reverse, scale_range)
    return _rho_a_result(sc, weights)


def _one_block_weights(corr: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eigh(corr)
    w = vecs[:, -1]
    return -w if w.sum() < 0 else w


def _rho_a_result(sc: _Scale, weights=None) -> MsgResult:
    source = "given"
    if weights is None:
        w = _one_block_weights(sc.corr)
        source = "one_block"
    else:
        w = np.asarray(weights, dtype=float).reshape(-1)
        if w.size != sc.k:
            raise ValueError(f"weights= needs one weight per item ({sc.k}); got {w.size}.")
    se, _ = _scale_label(sc)
    value = rho_a_value(sc.corr, w)
    res = _measure_result(
        "rho_a",
        M("rho_A{s}", "rho_A{s}", s=se),
        M(
            "A reliability that usually sits between alpha and rho_C (Dijkstra & Henseler, 2015). SmartPLS reports "
            "it; the usual standard is 0.70 or more.",
            "Reliabilitas yang biasanya berada di antara alpha dan rho_C (Dijkstra & Henseler, 2015). SmartPLS "
            "melaporkannya; standarnya 0,70 atau lebih.",
        ),
        "rho_A",
        "rho_A",
        value,
        sc,
        extra={
            "weights_from": source,
            "weights": dict(zip(sc.items, (w / np.sqrt(w @ sc.corr @ w)).tolist(), strict=True)),
        },
    )
    return res


def ave(items, *, reverse=None, scale_range=None, name: str = "scale") -> MsgResult:
    """Average variance extracted (Fornell & Larcker, 1981): how much of each item the shared idea explains.

    AVE is the mean of the squared standardized loadings; 0.50 or more means the idea explains at least
    half of what the items measure (convergent validity, Hair et al., 2022).
    """
    sc = _scale(items, name, reverse, scale_range)
    return _ave_result(sc)


def _ave_result(sc: _Scale) -> MsgResult:
    value = ave_value(sc.loadings)
    ok = value >= AVE_OK and not sc.against
    weak = [i for i, lam in zip(sc.items, sc.loadings, strict=True) if lam < LOADING_OK]
    v = format_number(value)
    se, _ = _scale_label(sc)
    from ._advice_core import and_list

    if ok:
        verdict = M(
            "AVE = {v}: the shared idea explains at least half of what the items measure (0.50 or more).",
            "AVE = {v}: konsep bersama menjelaskan setidaknya separuh dari yang diukur item (0,50 atau lebih).",
            v=v,
        )
        meaning = M(
            "The items mostly reflect the same idea rather than error (convergent validity).",
            "Item-item sebagian besar mencerminkan konsep yang sama, bukan galat (validitas konvergen).",
        )
        nxt = M(
            "Report AVE with the scale. If you have several scales, check HTMT to show they are distinct.",
            "Laporkan AVE bersama skala. Jika ada beberapa skala, periksa HTMT untuk menunjukkan bahwa skala-skala "
            "itu berbeda.",
        )
    elif sc.against:
        verdict = M(
            "AVE = {v}, but some items load the opposite way.",
            "AVE = {v}, tetapi ada item yang loading-nya berlawanan arah.",
            v=v,
        )
        meaning = M(
            "AVE squares the loadings, so it hides items that run the wrong way.",
            "AVE mengkuadratkan loading, jadi item yang terbalik arahnya tidak terlihat.",
        )
        nxt = _reverse_msg(sc.against)
    else:
        verdict = M(
            "AVE = {v}: below 0.50, so the items carry more error than shared idea.",
            "AVE = {v}: di bawah 0,50, jadi item-item lebih banyak berisi galat daripada konsep bersama.",
            v=v,
        )
        meaning = M(
            "Some items measure the idea only weakly. Convergent validity is not shown yet.",
            "Beberapa item hanya lemah mengukur konsep. Validitas konvergen belum terbukti.",
        )
        nxt = (
            M(
                "Items with loadings below 0.708 are {items}. Hair et al. (2022) suggest dropping an item with a "
                "loading between 0.40 and 0.708 only if that raises AVE or rho_C and the content stays covered; "
                "drop loadings below 0.40.",
                "Item dengan loading di bawah 0,708 adalah {items}. Hair dkk. (2022) menyarankan membuang item "
                "dengan loading 0,40 sampai 0,708 hanya jika itu menaikkan AVE atau rho_C dan isi konsep tetap "
                "tercakup; item dengan loading di bawah 0,40 dibuang.",
                items=and_list(weak),
            )
            if weak
            else M("Look again at the item wording.", "Periksa lagi kalimat item-itemnya.")
        )
    details = {
        "scale": sc.name,
        "items": sc.items,
        "n": sc.n,
        "loadings": dict(zip(sc.items, sc.loadings.tolist(), strict=True)),
        "weak_items": weak,
        "negative_items": sc.against,
        "drop_items": [i for i, lam in zip(sc.items, sc.loadings, strict=True) if lam < LOADING_DROP],
    }
    return make_result(
        key="ave",
        name=M("Average variance extracted (AVE){s}", "Average variance extracted (AVE){s}", s=se),
        checks=M(
            "How much of what each item measures is the shared idea, on average. 0.50 or more is the usual "
            "standard (Fornell & Larcker, 1981).",
            "Berapa bagian dari yang diukur tiap item yang merupakan konsep bersama, rata-rata. Standarnya 0,50 "
            "atau lebih (Fornell & Larcker, 1981).",
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        statistic=value,
        problem=not ok,
        statistic_name="AVE",
        outcome="ok" if ok else ("reversed" if sc.against else "low"),
        details=details,
    )


def _blocks(data: pd.DataFrame, scales: dict[str, list[str]]):
    cols = []
    for name, items in scales.items():
        items = list(items)
        missing = [c for c in items if c not in data.columns]
        if missing:
            raise KeyError(f"Scale {name!r} names columns that are not in the data: {missing}.")
        cols += items
    if len(set(cols)) != len(cols):
        raise ValueError("An item appears in more than one scale. Each item should belong to one scale.")
    return cols


def htmt(
    data: pd.DataFrame, scales: dict[str, list[str]], *, threshold: float = 0.85, kind: str = "htmt"
) -> MsgResult:
    """Heterotrait-monotrait ratio (HTMT) for every pair of scales: are they distinct ideas?

    Parameters
    ----------
    data : DataFrame
    scales : dict
        Scale name -> list of item columns, for example ``{"SAT": ["s1", "s2", "s3"], "LOY": [...]}``.
    threshold : float, default 0.85
        Henseler et al. (2015) suggest 0.85, or 0.90 for ideas that are close by nature.
    kind : {"htmt", "htmt2"}
        "htmt2" uses geometric means (Roemer et al., 2021).
    """
    if kind not in ("htmt", "htmt2"):
        raise ValueError("kind must be 'htmt' or 'htmt2'.")
    if len(scales) < 2:
        raise ValueError("HTMT compares scales, so it needs at least two.")
    cols = _blocks(data, scales)
    full = pd.DataFrame(data[cols]).astype(float).dropna()
    R = np.corrcoef(full.to_numpy(), rowvar=False)
    index = {c: i for i, c in enumerate(cols)}
    names = list(scales)
    table = pd.DataFrame(np.nan, index=names, columns=names)
    pairs = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            v = htmt_value(R, [index[c] for c in scales[a]], [index[c] for c in scales[b]], kind=kind)
            table.loc[b, a] = v
            pairs.append((a, b, v))
    finite = [p for p in pairs if p[2] == p[2]]
    worst = max(finite, key=lambda p: p[2]) if finite else None
    over = [(a, b, v) for a, b, v in finite if v >= threshold]
    from ._advice_core import and_list

    t = format_number(threshold, 2)
    if worst is None:
        verdict = M(
            "HTMT needs at least two items in each scale.",
            "HTMT membutuhkan setidaknya dua item di tiap skala.",
        )
        problem = None
        meaning = M("No pair could be compared.", "Tidak ada pasangan yang bisa dibandingkan.")
        nxt = M("Use scales with two or more items.", "Gunakan skala dengan dua item atau lebih.")
    elif not over:
        verdict = M(
            "Every pair is below {t} (highest: {a} and {b}, HTMT = {v}), so the scales measure distinct ideas.",
            "Setiap pasangan di bawah {t} (tertinggi: {a} dan {b}, HTMT = {v}), jadi skala-skala itu mengukur konsep "
            "yang berbeda.",
            t=t,
            a=worst[0],
            b=worst[1],
            v=format_number(worst[2]),
        )
        problem = False
        meaning = M(
            "Respondents tell the ideas apart, so you can treat them as separate variables (discriminant validity).",
            "Responden bisa membedakan konsep-konsep itu, jadi Anda bisa memperlakukannya sebagai variabel terpisah "
            "(validitas diskriminan).",
        )
        nxt = M(
            "Report the HTMT table. For a stronger claim, bootstrap it and show the upper limits stay below 1.",
            "Laporkan tabel HTMT. Untuk klaim yang lebih kuat, lakukan bootstrap dan tunjukkan batas atasnya tetap di "
            "bawah 1.",
        )
    else:
        verdict = M(
            "{n} pair(s) reach {t} or more: {pairs}. These scales may measure the same idea.",
            "{n} pasangan mencapai {t} atau lebih: {pairs}. Skala-skala ini mungkin mengukur konsep yang sama.",
            n=len(over),
            t=t,
            pairs=and_list([f"{a}-{b} ({format_number(v)})" for a, b, v in over]),
        )
        problem = True
        meaning = M(
            "Respondents may not see these as different ideas, so effects between them can be inflated.",
            "Responden mungkin tidak melihatnya sebagai konsep yang berbeda, jadi pengaruh di antara keduanya bisa "
            "terlalu besar.",
        )
        nxt = M(
            "Look for items that load on both ideas and reword or drop them, or combine the two scales if theory "
            "allows.",
            "Cari item yang mengukur kedua konsep lalu ubah kalimatnya atau buang, atau gabungkan kedua skala jika "
            "teori mengizinkan.",
        )
    return make_result(
        key="htmt",
        name=M("HTMT discriminant validity", "Validitas diskriminan HTMT"),
        checks=M(
            "Whether scales that should measure different ideas really do: the correlation between scales "
            "compared with the correlations within them (Henseler et al., 2015).",
            "Apakah skala yang seharusnya mengukur konsep berbeda memang begitu: korelasi antarskala dibandingkan "
            "dengan korelasi di dalam skala (Henseler dkk., 2015).",
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        statistic=None if worst is None else worst[2],
        problem=problem,
        statistic_name="highest HTMT",
        outcome="unclear" if problem is None else ("high" if problem else "ok"),
        details={"table": table, "pairs": pairs, "threshold": threshold, "kind": kind, "n": len(full)},
    )


# ---------------------------------------------------------------------------------------------------
# The one-call entry point
# ---------------------------------------------------------------------------------------------------


@dataclass
class ReliabilityReport(Report):
    """The result of :func:`plainmetrics.reliability`.

    It is a :class:`Report`, so ``print()``, ``.problems``, ``.write_up()`` and
    :func:`plainmetrics.advise` work on it.

    Attributes
    ----------
    scales : dict
        Scale name -> item list.
    """

    scales: dict[str, list[str]] = field(default_factory=dict)
    item_rows: list[dict[str, Any]] = field(default_factory=list)
    scale_rows: list[dict[str, Any]] = field(default_factory=list)

    def table(self) -> pd.DataFrame:
        """One row per scale: alpha, standardized alpha, omega, rho_A, rho_C and AVE."""
        return pd.DataFrame(self.scale_rows).set_index("scale")

    def items(self) -> pd.DataFrame:
        """One row per item: loading, corrected item-total correlation and alpha if the item is deleted."""
        return pd.DataFrame(self.item_rows).set_index(["scale", "item"])

    def htmt(self) -> pd.DataFrame | None:
        """The HTMT table (lower triangle), when there are two or more scales."""
        for r in self.results:
            if r.key == "htmt":
                return r.details["table"]
        return None

    def _tables_text(self, language: str) -> str:
        head = "Ringkasan reliabilitas" if language == "id" else "Reliability at a glance"
        cols = ["alpha", "alpha_std", "omega", "rho_A", "rho_C", "AVE"]
        lines = [head + ":", "  " + "scale".ljust(14) + "".join(c.rjust(10) for c in cols)]
        for row in self.scale_rows:
            lines.append(
                "  "
                + str(row["scale"])[:13].ljust(14)
                + "".join(format_number(row[c]).rjust(10) for c in cols)
            )
        h = self.htmt()
        if h is not None:
            lines.append("")
            lines.append("HTMT:")
            names = list(h.columns)
            lines.append("  " + "".ljust(14) + "".join(str(c)[:9].rjust(10) for c in names[:-1]))
            for r_name in names[1:]:
                vals = []
                for c_name in names[:-1]:
                    v = h.loc[r_name, c_name]
                    vals.append(("" if v != v else format_number(v)).rjust(10))
                lines.append("  " + str(r_name)[:13].ljust(14) + "".join(vals))
        return "\n".join(lines)

    def summary(self, language: str | None = None) -> str:
        language = _config.check_language(language or _config.language)
        return super().summary(language) + "\n\n" + self._tables_text(language)

    def to_markdown(self, level: str | None = None, language: str | None = None) -> str:
        language = _config.check_language(language or _config.language)
        tab = (
            self.table().to_markdown() if _has_tabulate() else "```\n" + self._tables_text(language) + "\n```"
        )
        return super().to_markdown(level, language) + "\n\n" + tab

    def _repr_html_(self) -> str:
        return super()._repr_html_() + self.table().to_html(float_format=lambda v: f"{v:.3f}")


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
    except ImportError:
        return False
    return True


def reliability(
    data,
    scales: dict[str, list[str]] | None = None,
    *,
    reverse=None,
    scale_range=None,
    ci: float = 0.95,
    htmt_threshold: float = 0.85,
) -> ReliabilityReport:
    """Every reliability and validity measure for one or more scales, in one call.

    Parameters
    ----------
    data : DataFrame
        Either the items of one scale (one column per item), or all your data together with ``scales=``.
    scales : dict, optional
        Scale name -> list of item columns, for example
        ``{"satisfaction": ["sat1", "sat2", "sat3"], "loyalty": ["loy1", "loy2", "loy3"]}``.
        With two or more scales, HTMT is added.
    reverse : list of str, optional
        Items to reverse-code first (negatively worded questions).
    scale_range : (min, max), optional
        The answer range, for example (1, 5), used to reverse items.
    ci : float, default 0.95
        Confidence level for alpha's interval.
    htmt_threshold : float, default 0.85

    Returns
    -------
    ReliabilityReport
        ``print(report)`` explains every measure; ``report.table()`` gives one row per scale with alpha,
        standardized alpha, omega, rho_A, rho_C and AVE; ``report.items()`` one row per item.

    Examples
    --------
    >>> import plainmetrics as pm
    >>> df = pm.datasets.holzinger()
    >>> rep = pm.reliability(df, {"visual": ["x1", "x2", "x3"], "textual": ["x4", "x5", "x6"]})
    >>> round(rep.table().loc["textual", "alpha"], 3)
    0.883
    """
    df = pd.DataFrame(data)
    if scales is None:
        scales = {"scale": [str(c) for c in df.columns]}
    else:
        scales = {str(k): [str(c) for c in v] for k, v in scales.items()}
        _blocks(df, scales)
    results: list[Result] = []
    notes: list[str] = []
    scale_rows: list[dict[str, Any]] = []
    item_rows: list[dict[str, Any]] = []
    rev = [reverse] if isinstance(reverse, str) else list(reverse or [])
    for name, cols in scales.items():
        sc = _scale(df[cols], name, [c for c in rev if c in cols], scale_range)
        a = _alpha_result(sc, ci)
        o = _omega_result(sc)
        ra = _rho_a_result(sc)
        rc = _rho_c_result(sc)
        av = _ave_result(sc)
        results += [a, o, ra, rc, av]
        if sc.dropped:
            notes.append(f"{name}: {sc.dropped} row(s) with missing answers were left out.")
        if sc.heywood:
            notes.append(
                f"{name}: one loading reached 1 (a Heywood case), so omega, rho_C and AVE for this scale are upper "
                "limits."
            )
        scale_rows.append(
            {
                "scale": name,
                "items": sc.k,
                "n": sc.n,
                "alpha": a.statistic,
                "alpha_std": a.details["standardized"],
                "omega": o.statistic,
                "rho_A": ra.statistic,
                "rho_C": rc.statistic,
                "AVE": av.statistic,
            }
        )
        for j, item in enumerate(sc.items):
            item_rows.append(
                {
                    "scale": name,
                    "item": item,
                    "loading": float(sc.loadings[j]),
                    "item_total_r": a.details["item_total"][item],
                    "alpha_if_deleted": a.details["if_deleted"][item],
                }
            )
    if len(scales) >= 2:
        results.append(htmt(df, scales, threshold=htmt_threshold))
    title = "Scale reliability" if len(scales) == 1 else f"Scale reliability ({len(scales)} scales)"
    return ReliabilityReport(
        title=title, results=results, notes=notes, scales=scales, item_rows=item_rows, scale_rows=scale_rows
    )
