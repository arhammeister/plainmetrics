"""PLS-SEM extras added in 0.5.0: model fit (SRMR, d_ULS), Q-squared by blindfolding and BCa intervals.

Every number is checked against R:

* SRMR and d_ULS as ``cSEM::calculateSRMR`` and ``cSEM::calculateDL`` (cSEM 0.7.1, traditional PLS with
  ``.disattenuate = FALSE``), for the saturated and the estimated model (Henseler et al., 2014; 2016).
* Q-squared (Stone-Geisser) by blindfolding as ``semPLS::qSquared`` (semPLS 1.0-10, cross-validated
  redundancy, mean replacement of the omitted values; Wold, 1982; Hair et al., 2019).
* BCa intervals as ``boot::boot.ci(type = "bca")`` with jackknife influence values (Efron, 1987; Davison &
  Hinkley, 1997, section 5.3).

The reference script is ``tests/reference/pls_extras.R``; its numbers are in
``tests/data/pls_extras_reference.json``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy import stats

from ._i18n import LABELS as _LABELS
from ._msgresult import M, MsgResult, make_result
from ._pls_sem_core import Layout, PLSError, Spec, estimate, run_model, total_effects

if TYPE_CHECKING:  # pragma: no cover - imports for type checkers only
    from .pls_sem import PLSSEMResult

for _en, _id in {
    "lowest Q2": "Q2 terendah",
    "effects whose conclusion changes": "efek yang kesimpulannya berubah",
}.items():
    _LABELS["id"].setdefault(_en, _id)

__all__ = ["bca_interval", "implied_correlation", "fit_indices", "blindfolding", "bca"]

#: Henseler et al. (2016): an SRMR below 0.08 suggests a good fit; Hair et al. (2022) treat it with caution.
SRMR_GOOD = 0.08
SRMR_OK = 0.10


# ---------------------------------------------------------------------------------------------------
# BCa interval (as boot::boot.ci, type = "bca")
# ---------------------------------------------------------------------------------------------------


def _norm_inter(t: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Quantiles of the sorted draws ``t`` on the normal scale, as boot's ``norm.inter``."""
    t = np.sort(t[np.isfinite(t)])
    r = t.size
    rk = (r + 1) * alpha
    k = np.floor(rk).astype(int)
    out = np.empty(alpha.size)
    for i, (ki, rki, ai) in enumerate(zip(k, rk, alpha, strict=True)):
        if ki == rki and 1 <= ki <= r:  # an exact order statistic
            out[i] = t[ki - 1]
        elif ki < 1:  # beyond the smallest draw: the extreme value (boot warns here)
            out[i] = t[0]
        elif ki >= r:
            out[i] = t[-1]
        else:
            lo = stats.norm.ppf(ki / (r + 1))
            hi = stats.norm.ppf((ki + 1) / (r + 1))
            out[i] = t[ki - 1] + (stats.norm.ppf(ai) - lo) / (hi - lo) * (t[ki] - t[ki - 1])
    return out


def bca_interval(t0: float, t: np.ndarray, influence: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Bias-corrected and accelerated (BCa) bootstrap interval.

    Parameters
    ----------
    t0 : float
        The estimate on the full data.
    t : array
        The bootstrap draws of the estimate.
    influence : array
        Empirical influence values, one per case; from the jackknife they are
        ``(n - 1) * (t0 - jack_i)`` (boot's ``empinf(type = "jack")``).
    level : float, default 0.95
        Coverage of the two-sided interval.

    Returns
    -------
    (float, float)
        Lower and upper limit; ``(nan, nan)`` when all draws lie on one side
        of ``t0`` (the bias correction is then infinite).
    """
    t = np.asarray(t, dtype=float)
    t = t[np.isfinite(t)]
    infl = np.asarray(influence, dtype=float)
    share = float(np.mean(t < t0)) if t.size else float("nan")
    if not 0 < share < 1:
        return float("nan"), float("nan")
    z0 = float(stats.norm.ppf(share))
    denom = float(np.sum(infl**2)) ** 1.5
    a = float(np.sum(infl**3)) / (6 * denom) if denom > 0 else 0.0
    zalpha = stats.norm.ppf(np.array([(1 - level) / 2, 1 - (1 - level) / 2]))
    adj = stats.norm.cdf(z0 + (z0 + zalpha) / (1 - a * (z0 + zalpha)))
    lo, hi = _norm_inter(t, adj)
    return float(lo), float(hi)


def jackknife_influence(jack: np.ndarray, t0: float | np.ndarray) -> np.ndarray:
    """Jackknife influence values ``(n - 1) * (t0 - jack_i)``, as R boot's ``usual.jack``."""
    jack = np.asarray(jack, dtype=float)
    return np.asarray((jack.shape[0] - 1) * (np.asarray(t0, dtype=float) - jack))


# ---------------------------------------------------------------------------------------------------
# Model-implied correlations, SRMR and d_ULS (as cSEM)
# ---------------------------------------------------------------------------------------------------


def implied_correlation(
    loadings: np.ndarray,
    construct_corr: np.ndarray,
    paths: np.ndarray,
    lay: Layout,
    s: np.ndarray,
    saturated: bool,
) -> np.ndarray:
    """Model-implied indicator correlations (cSEM ``fit()``).

    Reflective and single-item constructs are treated as common factors
    (``lambda_i * lambda_j * cor(constructs)``); indicators of the same
    formative construct keep their observed correlation. The saturated model
    uses the correlations of the construct scores; the estimated model the
    correlations implied by the paths (recursive model).
    """
    m = construct_corr.shape[0]
    v = construct_corr.copy()
    if not saturated and lay.endogenous:
        endo = np.array(lay.endogenous)
        exo = np.array([j for j in range(m) if j not in set(lay.endogenous)])
        bt = paths.T  # rows: outcome, columns: predictor
        b = bt[np.ix_(endo, endo)]
        g = bt[np.ix_(endo, exo)]
        phi = construct_corr[np.ix_(exo, exo)]
        zeta = 1 - np.sum(bt * construct_corr, axis=1)
        psi = np.diag(zeta[endo])
        inv = np.linalg.inv(np.eye(endo.size) - b)
        exo_endo = phi @ g.T @ inv.T
        endo_endo = inv @ (g @ phi @ g.T + psi) @ inv.T
        np.fill_diagonal(endo_endo, 1.0)
        v = np.eye(m)
        v[np.ix_(exo, exo)] = phi
        v[np.ix_(exo, endo)] = exo_endo
        v[np.ix_(endo, exo)] = exo_endo.T
        v[np.ix_(endo, endo)] = endo_endo
    lam = loadings.T  # constructs x items
    theta = np.diag(np.diag(s) - np.diag(lam.T @ lam))
    sigma = lam.T @ v @ lam + theta
    modes = [lay.spec.modes[c] for c in lay.spec.constructs]
    for k, blk in enumerate(lay.blocks):
        if modes[k] == "B":
            sigma[np.ix_(blk, blk)] = s[np.ix_(blk, blk)]
    return np.asarray(sigma)


def _cov2cor(x: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.diag(x))
    return np.asarray(x / np.outer(d, d))


def srmr(s: np.ndarray, sigma: np.ndarray) -> float:
    """Standardized root mean square residual over the lower triangle with the diagonal (cSEM)."""
    diff = _cov2cor(s) - _cov2cor(sigma)
    low = diff[np.tril_indices(diff.shape[0])]
    return float(math.sqrt(float(np.mean(low**2))))


def d_uls(s: np.ndarray, sigma: np.ndarray) -> float:
    """Squared Euclidean distance between observed and implied correlations, halved (cSEM ``calculateDL``)."""
    return float(0.5 * np.sum((s - sigma) ** 2))


@dataclass
class _Plain:
    """The pieces of a fitted model these extras need (models without higher-order or interaction terms)."""

    lay: Layout
    z: np.ndarray
    loadings: np.ndarray
    paths: np.ndarray
    construct_corr: np.ndarray


def _plain(fit: PLSSEMResult, what: str) -> _Plain:
    if fit.hoc or fit.interactions or fit._spec is None or fit._x is None:
        raise ValueError(
            f"{what} is available for models without higher-order constructs and without interaction terms. "
            "Run it on the first-stage model (fit.first_stage) or on the main-effects model."
        )
    lay = Layout.of(fit._spec)
    est = estimate(fit._x, lay, fit.weighting, fit.max_iter, fit.tol)
    r = np.corrcoef(est.scores, rowvar=False)
    return _Plain(lay=lay, z=est.z, loadings=est.loadings, paths=est.paths, construct_corr=np.atleast_2d(r))


def fit_indices(fit: PLSSEMResult) -> MsgResult:
    """SRMR and d_ULS of the saturated and the estimated model (see :meth:`PLSSEMResult.fit_indices`)."""
    p = _plain(fit, "The model fit (SRMR)")
    s = (p.z.T @ p.z) / (p.z.shape[0] - 1)
    rows = []
    for name, saturated in (("saturated", True), ("estimated", False)):
        sigma = implied_correlation(p.loadings, p.construct_corr, p.paths, p.lay, s, saturated)
        rows.append({"model": name, "srmr": srmr(s, sigma), "d_uls": d_uls(s, sigma)})
    table = pd.DataFrame(rows).set_index("model")
    value = float(table.loc["estimated", "srmr"])
    sat = float(table.loc["saturated", "srmr"])
    shown = M("{v}", "{v}", v=f"{value:.3f}")
    if value < SRMR_GOOD:
        outcome, problem = "good", False
        verdict = M(
            "The model fits the data well: SRMR = {v} (below {cut}).",
            "Model cocok dengan data: SRMR = {v} (di bawah {cut}).",
            v=shown,
            cut=f"{SRMR_GOOD:.2f}",
        )
        meaning = M(
            "The correlations the model implies are close to the correlations in your data.",
            "Korelasi yang diturunkan dari model dekat dengan korelasi di data Anda.",
        )
        nxt = M(
            "Report the SRMR as extra support. In PLS-SEM it is a supporting number, not a pass-or-fail test: "
            "the loadings, reliability, HTMT and R-squared still matter most.",
            "Laporkan SRMR sebagai dukungan tambahan. Di PLS-SEM, SRMR hanya angka pendukung, bukan uji lulus atau "
            "gagal: loading, reliabilitas, HTMT dan R-squared tetap yang utama.",
        )
    elif value < SRMR_OK:
        outcome, problem = "acceptable", None
        verdict = M(
            "The model fit is acceptable: SRMR = {v} (between {good} and {ok}).",
            "Kecocokan model dapat diterima: SRMR = {v} (antara {good} dan {ok}).",
            v=shown,
            good=f"{SRMR_GOOD:.2f}",
            ok=f"{SRMR_OK:.2f}",
        )
        meaning = M(
            "The implied correlations are a little away from your data, within the usual tolerance.",
            "Korelasi yang diturunkan model sedikit menjauh dari data Anda, masih dalam batas yang biasa.",
        )
        nxt = M(
            "Report it and say that 0.10 is the more lenient cut-off. Look at missing paths between constructs "
            "that theory supports.",
            "Laporkan, dan sebutkan bahwa 0,10 adalah batas yang lebih longgar. Periksa jalur antar-konstruk yang "
            "didukung teori tetapi belum ada di model.",
        )
    else:
        outcome, problem = "poor", True
        verdict = M(
            "The model does not fit the data well: SRMR = {v} (above {ok}).",
            "Model kurang cocok dengan data: SRMR = {v} (di atas {ok}).",
            v=shown,
            ok=f"{SRMR_OK:.2f}",
        )
        meaning = M(
            "The correlations the model implies differ clearly from the correlations in your data.",
            "Korelasi yang diturunkan model jelas berbeda dari korelasi di data Anda.",
        )
        nxt = M(
            "Compare with the saturated model (SRMR {sat}). If that one fits much better, the structural model "
            "leaves out paths the data need; check theory for them. If both are high, look at weak items first.",
            "Bandingkan dengan model jenuh (SRMR {sat}). Jika model jenuh jauh lebih cocok, model struktural "
            "melewatkan jalur yang dibutuhkan data; periksa teori untuk jalur itu. Jika keduanya tinggi, periksa "
            "dulu item yang lemah.",
            sat=f"{sat:.3f}",
        )
    return make_result(
        key="pls_srmr",
        name=M("PLS-SEM model fit (SRMR)", "Kecocokan model PLS-SEM (SRMR)"),
        checks=M(
            "How far the correlations implied by the model are from the observed correlations. Below 0.08 is good, "
            "below 0.10 acceptable (Henseler et al., 2016).",
            "Seberapa jauh korelasi yang diturunkan model dari korelasi yang teramati. Di bawah 0,08 baik, di bawah "
            "0,10 dapat diterima (Henseler dkk., 2016).",
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        statistic=value,
        problem=problem,
        statistic_name="SRMR",
        outcome=outcome,
        details={"table": table, "srmr_saturated": sat, "srmr_estimated": value},
    )


# ---------------------------------------------------------------------------------------------------
# Q-squared by blindfolding (as semPLS::qSquared)
# ---------------------------------------------------------------------------------------------------


def _omitted(n: int, k: int, d: int, j: int, by: str) -> np.ndarray:
    """Boolean n x k mask of the values left out in round ``j`` (0-based)."""
    mask = np.zeros((n, k), dtype=bool)
    if by == "cases":
        mask[j::d, :] = True
    else:  # data points, counted down the columns as R does
        pos = np.arange(j, n * k, d)
        mask[pos % n, pos // n] = True
    return mask


def q2_blindfold(
    z: np.ndarray, lay: Layout, scheme: str, max_iter: int, tol: float, d: int, by: str
) -> pd.DataFrame:
    """Cross-validated redundancy Q-squared for every reflective endogenous construct."""
    n = z.shape[0]
    cons = lay.spec.constructs
    rows = []
    for i in lay.endogenous:
        if lay.spec.modes[cons[i]] == "B":
            continue
        blk = lay.blocks[i]
        others = np.array([c for c in range(len(cons)) if c != i])
        sse = sso = 0.0
        for j in range(d):
            mask = _omitted(n, blk.size, d, j, by)
            zb = z.copy()
            sub = zb[:, blk]
            sub[mask] = np.nan
            means = np.nanmean(sub, axis=0)
            filled = np.where(mask, means, sub)
            zb[:, blk] = filled
            est = estimate(zb, lay, scheme, max_iter, tol)
            for col, item in enumerate(blk):
                rows_out = mask[:, col]
                if not rows_out.any():
                    continue
                pred = est.scores[np.ix_(rows_out, others)] @ est.paths[others, i] * est.loadings[item, i]
                pred = pred * est.sd[item] + est.mean[item]
                sse += float(np.sum((z[rows_out, item] - pred) ** 2))
                sso += float(np.sum((z[rows_out, item] - means[col]) ** 2))
        rows.append({"construct": cons[i], "q2": 1 - sse / sso, "sse": sse, "sso": sso})
    return pd.DataFrame(rows, columns=["construct", "q2", "sse", "sso"])


def _q2_size(v: float) -> str:
    """Hair, Risher, Sarstedt and Ringle (2019): above 0, 0.25 and 0.50 mean small, medium and large predictive relevance."""
    if not np.isfinite(v) or v <= 0:
        return "none"
    if v < 0.25:
        return "small"
    if v < 0.5:
        return "medium"
    return "large"


_SIZE_ID = {"none": "tidak ada", "small": "kecil", "medium": "sedang", "large": "besar"}


def blindfolding(fit: PLSSEMResult, omission: int = 7, by: str = "data points") -> MsgResult:
    """Q-squared of each reflective endogenous construct (see :meth:`PLSSEMResult.blindfolding`)."""
    if (
        isinstance(omission, bool)
        or not isinstance(omission, (int, np.integer))
        or not 2 <= omission <= fit.nobs // 2
    ):
        raise ValueError(
            f"omission must be a whole number from 2 to half the number of rows ({fit.nobs // 2}); "
            f"5 to 12 is usual and 7 is the common choice, not {omission!r}."
        )
    how = str(by).lower().replace("_", " ")
    if how not in ("data points", "cases"):
        raise ValueError(f"by must be 'data points' (the usual choice) or 'cases', not {by!r}.")
    p = _plain(fit, "Blindfolding (Q-squared)")
    try:
        table = q2_blindfold(p.z, p.lay, fit.weighting, fit.max_iter, fit.tol, int(omission), how)
    except (PLSError, np.linalg.LinAlgError) as err:  # pragma: no cover - defensive
        raise ValueError(
            "A blindfolding round could not be estimated. Try another omission distance."
        ) from err
    if table.empty:
        raise ValueError(
            "Blindfolding needs at least one reflective (=~) endogenous construct; this model has none."
        )
    table["relevance"] = [_q2_size(v) for v in table["q2"]]
    table = table.set_index("construct")
    fit.q2 = table
    weak = [c for c, v in table["q2"].items() if not v > 0]
    lowest = str(table["q2"].idxmin())
    low_v = float(table["q2"].min())
    listing_en = ", ".join(
        f"{c} ({v:.3f}, {s})" for c, v, s in zip(table.index, table["q2"], table["relevance"], strict=True)
    )
    listing_id = ", ".join(
        f"{c} ({v:.3f}, {_SIZE_ID[s]})"
        for c, v, s in zip(table.index, table["q2"], table["relevance"], strict=True)
    )
    note_en = note_id = ""
    if fit.nobs % int(omission) == 0:
        note_en = f" The number of rows ({fit.nobs}) divides evenly by {omission}; a distance that does not divide it is usually advised."
        note_id = f" Jumlah baris ({fit.nobs}) habis dibagi {omission}; biasanya disarankan jarak yang tidak membagi habis."
    if weak:
        verdict = M(
            "Some outcomes have no predictive relevance (Q-squared at or below 0): {list}.",
            "Beberapa variabel hasil tidak punya relevansi prediktif (Q-squared 0 atau kurang): {list}.",
            list=", ".join(weak),
        )
        meaning = M(
            "For these constructs the model predicts the left-out answers no better than their average does.",
            "Untuk konstruk ini, model tidak memprediksi jawaban yang disembunyikan lebih baik daripada rata-ratanya.",
        )
        nxt = M(
            "Report it honestly and look for stronger predictors of these constructs. Also run fit.plspredict(), "
            "the newer out-of-sample check.{note}",
            "Laporkan apa adanya dan cari prediktor yang lebih kuat untuk konstruk ini. Jalankan juga fit.plspredict(), "
            "uji prediksi di luar sampel yang lebih baru.{note}",
            note=M("{a}", "{b}", a=note_en, b=note_id),
        )
        outcome, problem = "none", True
    else:
        verdict = M(
            "Every outcome has predictive relevance: {a}.",
            "Semua variabel hasil punya relevansi prediktif: {b}.",
            a=listing_en,
            b=listing_id,
        )
        meaning = M(
            "When answers are hidden one part at a time, the model predicts them better than their average does.",
            "Ketika jawaban disembunyikan sebagian demi sebagian, model memprediksinya lebih baik daripada rata-ratanya.",
        )
        nxt = M(
            "Report Q-squared next to R-squared (above 0, 0.25 and 0.50 mean small, medium and large relevance). "
            "Hair et al. (2022) prefer PLSpredict today, so add fit.plspredict() too.{a}",
            "Laporkan Q-squared di samping R-squared (di atas 0, 0,25 dan 0,50 berarti relevansi kecil, sedang dan "
            "besar). Hair dkk. (2022) kini lebih menganjurkan PLSpredict, jadi tambahkan juga fit.plspredict().{b}",
            a=note_en,
            b=note_id,
        )
        outcome, problem = _q2_size(low_v), False
    return make_result(
        key="pls_q2",
        name=M("PLS-SEM Q-squared (blindfolding)", "Q-squared PLS-SEM (blindfolding)"),
        checks=M(
            "Hides every {d}th answer of an outcome's items in turn, re-estimates the model and checks how well it "
            "predicts the hidden answers (Stone-Geisser Q-squared). Above 0 means the model has predictive relevance.",
            "Menyembunyikan setiap jawaban ke-{d} dari item variabel hasil secara bergantian, mengestimasi ulang model "
            "dan memeriksa seberapa baik model memprediksi jawaban yang disembunyikan (Q-squared Stone-Geisser). Di "
            "atas 0 berarti model punya relevansi prediktif.",
            d=str(int(omission)),
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        statistic=low_v,
        problem=problem,
        statistic_name="lowest Q2",
        outcome=outcome,
        details={"table": table, "omission": int(omission), "by": how, "lowest": lowest},
    )


# ---------------------------------------------------------------------------------------------------
# BCa intervals for paths, total and indirect effects
# ---------------------------------------------------------------------------------------------------


def _base_items(spec: Spec) -> list[str]:
    base = spec.first_stage() if spec.hoc else (spec.without_interactions() if spec.interactions else spec)
    return list(base.all_items)


def _jackknife_paths(fit: PLSSEMResult) -> np.ndarray:
    """Path matrices with each case left out in turn (n x m x m)."""
    assert fit._x is not None and fit._spec is not None  # noqa: S101 - always set by pm.pls_sem()
    x = fit._x
    items = _base_items(fit._spec)
    out = []
    for i in range(x.shape[0]):
        keep = np.ones(x.shape[0], dtype=bool)
        keep[i] = False
        est, _, _ = run_model(x[keep], items, fit._spec, fit.weighting, fit.max_iter, fit.tol)
        out.append(est.paths)
    return np.array(out)


def bca(fit: PLSSEMResult, ci: float | None = None) -> MsgResult:
    """BCa intervals of the paths, total effects and indirect effects (see :meth:`PLSSEMResult.bca`)."""
    if fit.boot is None:
        raise ValueError("BCa intervals need the bootstrap. Refit with pm.pls_sem(..., bootstrap=5000).")
    level = fit.ci if ci is None else ci
    if isinstance(level, bool) or not isinstance(level, (int, float)) or not 0.5 <= float(level) < 1:
        raise ValueError(f"ci must be a number from 0.5 to below 1, such as 0.95, not {ci!r}.")
    level = float(level)
    try:
        jack = _jackknife_paths(fit)
    except (PLSError, np.linalg.LinAlgError) as err:  # pragma: no cover - defensive
        raise ValueError(
            "The model could not be re-estimated with one case left out; BCa is not available."
        ) from err
    idx = {c: k for k, c in enumerate(fit.constructs)}
    boot_paths = fit.boot.paths
    jack_total = np.array([total_effects(p) for p in jack])

    def interval(t0: float, draws: np.ndarray, jv: np.ndarray) -> tuple[float, float]:
        return bca_interval(t0, draws, jackknife_influence(jv, t0), level)

    def add(
        table: pd.DataFrame, t0s: list[float], draws: list[np.ndarray], jacks: list[np.ndarray]
    ) -> pd.DataFrame:
        out = table.copy()
        lims = [interval(a, b, c) for a, b, c in zip(t0s, draws, jacks, strict=True)]
        out["bca_low"] = [lo for lo, _ in lims]
        out["bca_high"] = [hi for _, hi in lims]
        out["bca_significant"] = [bool(lo > 0 or hi < 0) for lo, hi in lims]
        return out

    pth = fit.paths
    a = [idx[r] for r in pth["from"]]
    b = [idx[r] for r in pth["to"]]
    paths = add(
        pth,
        [float(v) for v in pth["estimate"]],
        [boot_paths[:, i, j] for i, j in zip(a, b, strict=True)],
        [jack[:, i, j] for i, j in zip(a, b, strict=True)],
    )
    tot = fit.total_effects
    ta = [idx[r] for r in tot["from"]]
    tb = [idx[r] for r in tot["to"]]
    total = add(
        tot,
        [float(v) for v in tot["estimate"]],
        [fit.boot.total[:, i, j] for i, j in zip(ta, tb, strict=True)],
        [jack_total[:, i, j] for i, j in zip(ta, tb, strict=True)],
    )
    ind = fit.indirect_effects
    chains = [[idx[c] for c in str(e).split(" -> ")] for e in ind["effect"]] if len(ind) else []

    def chain_product(mats: np.ndarray, chain: list[int]) -> np.ndarray:
        prod = np.ones(mats.shape[0])
        for u, v in zip(chain[:-1], chain[1:], strict=True):
            prod = prod * mats[:, u, v]
        return prod

    indirect = add(
        ind,
        [float(v) for v in ind["estimate"]] if len(ind) else [],
        [chain_product(boot_paths, ch) for ch in chains],
        [chain_product(jack, ch) for ch in chains],
    )
    fit.bca_paths, fit.bca_total, fit.bca_indirect = paths, total, indirect
    changed = [
        f"{r['from']} -> {r['to']}"
        for _, r in paths.iterrows()
        if "significant" in paths.columns and bool(r["significant"]) != bool(r["bca_significant"])
    ] + [
        str(r["effect"])
        for _, r in indirect.iterrows()
        if "significant" in indirect.columns and bool(r["significant"]) != bool(r["bca_significant"])
    ]
    pct = round(level * 100)
    if changed:
        verdict = M(
            "The BCa intervals change the conclusion for: {list}.",
            "Interval BCa mengubah kesimpulan untuk: {list}.",
            list=", ".join(changed),
        )
        meaning = M(
            "These effects sit near the edge of significance: one kind of interval includes 0 and the other does not.",
            "Efek-efek ini berada di batas signifikansi: satu jenis interval mencakup 0 dan yang lain tidak.",
        )
        nxt = M(
            "Say which interval you report (BCa corrects for bias and skew; Hair et al., 2022, accept both) and "
            "describe these effects as borderline rather than clear.",
            "Sebutkan interval mana yang Anda laporkan (BCa mengoreksi bias dan kemencengan; Hair dkk., 2022, "
            "menerima keduanya) dan gambarkan efek ini sebagai di perbatasan, bukan jelas.",
        )
        outcome, problem = "changed", None
    else:
        verdict = M(
            "The {pct}% BCa intervals agree with the percentile intervals on every path and indirect effect.",
            "Interval BCa {pct}% sama kesimpulannya dengan interval persentil untuk semua jalur dan efek tidak langsung.",
            pct=str(pct),
        )
        meaning = M(
            "Correcting the intervals for bias and skew does not change which effects are significant.",
            "Mengoreksi interval untuk bias dan kemencengan tidak mengubah efek mana yang signifikan.",
        )
        nxt = M(
            "Report either interval; the BCa limits are in fit.bca_paths and fit.bca_indirect.",
            "Laporkan salah satu interval; batas BCa ada di fit.bca_paths dan fit.bca_indirect.",
        )
        outcome, problem = "same", False
    return make_result(
        key="pls_bca",
        name=M("PLS-SEM BCa bootstrap intervals", "Interval bootstrap BCa PLS-SEM"),
        checks=M(
            "Bias-corrected and accelerated (BCa) intervals of every path, total and indirect effect, from the same "
            "bootstrap draws plus a jackknife (Efron, 1987).",
            "Interval bias-corrected and accelerated (BCa) untuk setiap jalur, efek total dan efek tidak langsung, "
            "dari hasil bootstrap yang sama ditambah jackknife (Efron, 1987).",
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        statistic=float(len(changed)),
        problem=problem,
        statistic_name="effects whose conclusion changes",
        outcome=outcome,
        details={"paths": paths, "total": total, "indirect": indirect, "changed": changed, "ci": level},
    )
