"""Numerical core of principal components, principal component regression and PLS regression.

Everything here works on plain numpy arrays. The algorithms follow R so that
results can be checked number by number:

- PCA follows ``stats::prcomp`` (singular value decomposition of the centred,
  optionally scaled data; divisor ``n - 1``), and ``stats::princomp`` when the
  divisor ``n`` is chosen.
- PCR follows ``pls::svdpc.fit`` and PLS regression follows
  ``pls::kernelpls.fit`` (Dayal & MacGregor, 1997) and ``pls::oscorespls.fit``
  (NIPALS with orthogonal scores), as called by ``pls::mvr`` (Mevik & Wehrens,
  2007).
- Cross-validation follows ``pls::mvrCv`` and ``pls::cvsegments``; the choice
  of the number of components follows ``pls::selectNcomp``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats

Array = np.ndarray

_EPS = float(np.finfo(float).eps) ** 0.5


# ---------------------------------------------------------------------------------------------------
# Signs
# ---------------------------------------------------------------------------------------------------


def sign_flips(vectors: Array) -> Array:
    """+1/-1 per column so that the entry with the largest absolute value is positive.

    The sign of a principal component (or PLS component) is arbitrary: flipping
    it changes nothing in the fit. A fixed rule makes results repeatable.
    """
    vectors = np.atleast_2d(vectors)
    idx = np.argmax(np.abs(vectors), axis=0)
    signs = np.sign(vectors[idx, np.arange(vectors.shape[1])])
    signs[signs == 0] = 1.0
    return signs


# ---------------------------------------------------------------------------------------------------
# PCA
# ---------------------------------------------------------------------------------------------------


@dataclass
class PCAFit:
    """Raw numbers of a principal component analysis."""

    means: Array
    scales: Array
    sdev: Array
    rotation: Array
    scores: Array
    ddof: int


def pca_fit(X: Array, *, scale: bool, ddof: int = 1) -> PCAFit:
    """PCA as ``prcomp(X, scale. = scale)`` (``ddof=1``) or ``princomp(X, cor = scale)`` (``ddof=0``)."""
    n = X.shape[0]
    means = X.mean(axis=0)
    Xc = X - means
    scales = np.sqrt((Xc**2).sum(axis=0) / (n - ddof)) if scale else np.ones(X.shape[1])
    Z = Xc / scales
    U, d, Vt = np.linalg.svd(Z, full_matrices=False)
    k = min(n, X.shape[1])
    U, d, V = U[:, :k], d[:k], Vt[:k].T
    signs = sign_flips(V)
    V = V * signs
    U = U * signs
    sdev = d / np.sqrt(n - ddof)
    scores = U * d
    return PCAFit(means=means, scales=scales, sdev=sdev, rotation=V, scores=scores, ddof=ddof)


def broken_stick(p: int) -> Array:
    """Expected share of variance of each component if the total were split at random (Jackson, 1993)."""
    inv = 1.0 / np.arange(1, p + 1)
    return np.array([inv[k:].sum() / p for k in range(p)])


# ---------------------------------------------------------------------------------------------------
# Outliers in score space
# ---------------------------------------------------------------------------------------------------


def hotelling_t2(scores: Array, variances: Array) -> Array:
    """Hotelling's T-squared of each row: sum of squared scores divided by each score's variance."""
    return np.asarray(((scores**2) / variances).sum(axis=1))


def t2_limit(n: int, a: int, level: float) -> float:
    """Upper limit of T-squared for the observations used to fit the model.

    Tracy, Young and Mason (1992): T2 follows ((n - 1)^2 / n) Beta(a/2, (n - a - 1)/2).
    """
    if n - a - 1 <= 0:
        return float("nan")
    return float((n - 1) ** 2 / n * stats.beta.ppf(level, a / 2.0, (n - a - 1) / 2.0))


def q_limit(residual_eigenvalues: Array, level: float) -> float:
    """Upper limit of the Q residual (squared prediction error), Jackson and Mudholkar (1979)."""
    lam = np.asarray(residual_eigenvalues, dtype=float)
    lam = lam[lam > 1e-12 * max(1.0, float(lam.max(initial=0.0)))]
    if lam.size == 0:
        return float("nan")
    t1, t2, t3 = (float((lam**i).sum()) for i in (1, 2, 3))
    h0 = 1.0 - 2.0 * t1 * t3 / (3.0 * t2**2)
    if h0 <= 0:  # pragma: no cover - only for pathological spectra
        h0 = 1e-4
    c = float(stats.norm.ppf(level))
    inner = c * np.sqrt(2.0 * t2 * h0**2) / t1 + 1.0 + t2 * h0 * (h0 - 1.0) / t1**2
    return float(t1 * inner ** (1.0 / h0))


# ---------------------------------------------------------------------------------------------------
# PCR and PLS regression
# ---------------------------------------------------------------------------------------------------


@dataclass
class MvrFit:
    """Raw numbers of a PCR or PLS fit on (possibly scaled) X, as in ``pls::mvr``.

    ``coefficients`` has shape (predictors, responses, components) and is on
    the scale of the X that was passed in (scaled X when ``scale=True``).
    """

    coefficients: Array
    Xmeans: Array
    Ymeans: Array
    scores: Array
    loadings: Array
    weights: Array | None
    projection: Array
    Yloadings: Array
    Yscores: Array | None
    fitted: Array
    residuals: Array
    Xvar: Array
    Xtotvar: float


def svdpc_fit(X: Array, Y: Array, ncomp: int, *, stripped: bool = False) -> MvrFit:
    """Principal component regression, as ``pls:::svdpc.fit``."""
    n, p = X.shape
    m = Y.shape[1]
    Xmeans = X.mean(axis=0)
    Ymeans = Y.mean(axis=0)
    Xc = X - Xmeans
    Yc = Y - Ymeans
    U, d, Vt = np.linalg.svd(Xc, full_matrices=False)
    D = d[:ncomp]
    P = Vt[:ncomp].T
    if not stripped:
        signs = sign_flips(P)
        P = P * signs
        U = U[:, :ncomp] * signs
    TT = U[:, :ncomp] * D
    tQ = (TT.T @ Yc) / (D**2)[:, None]
    B = np.zeros((p, m, ncomp))
    fitted = np.zeros((n, m, ncomp))
    for a in range(ncomp):
        B[:, :, a] = P[:, : a + 1] @ tQ[: a + 1]
        if not stripped:
            fitted[:, :, a] = TT[:, : a + 1] @ tQ[: a + 1]
    residuals = Yc[:, :, None] - fitted
    return MvrFit(
        coefficients=B,
        Xmeans=Xmeans,
        Ymeans=Ymeans,
        scores=TT,
        loadings=P,
        weights=None,
        projection=P,
        Yloadings=tQ.T,
        Yscores=None,
        fitted=fitted + Ymeans[None, :, None],
        residuals=residuals,
        Xvar=D**2,
        Xtotvar=float((Xc**2).sum()),
    )


def kernelpls_fit(X: Array, Y: Array, ncomp: int, *, stripped: bool = False) -> MvrFit:
    """PLS regression with the kernel algorithm of Dayal and MacGregor (1997), as ``pls:::kernelpls.fit``."""
    n, p = X.shape
    m = Y.shape[1]
    Xmeans = X.mean(axis=0)
    Ymeans = Y.mean(axis=0)
    Xc = X - Xmeans
    Yc = Y - Ymeans
    R = np.zeros((p, ncomp))
    P = np.zeros((p, ncomp))
    W = np.zeros((p, ncomp))
    tQ = np.zeros((ncomp, m))
    TT = np.zeros((n, ncomp))
    U = np.zeros((n, ncomp))
    tsqs = np.ones(ncomp)
    B = np.zeros((p, m, ncomp))
    fitted = np.zeros((n, m, ncomp))
    XtY = Xc.T @ Yc
    for a in range(ncomp):
        if m == 1:
            w = XtY[:, 0] / np.sqrt(float(XtY[:, 0] @ XtY[:, 0]))
        elif m < p:
            _, vecs = np.linalg.eigh(XtY.T @ XtY)
            q = vecs[:, -1]
            w = XtY @ q
            w = w / np.sqrt(float(w @ w))
        else:
            _, vecs = np.linalg.eigh(XtY @ XtY.T)
            w = vecs[:, -1]
        r = w.copy()
        for j in range(a):
            r = r - float(P[:, j] @ w) * R[:, j]
        t = Xc @ r
        tsq = float(t @ t)
        pa = (Xc.T @ t) / tsq
        qa = (XtY.T @ r) / tsq
        XtY = XtY - tsq * np.outer(pa, qa)
        R[:, a], P[:, a], W[:, a], tQ[a] = r, pa, w, qa
        B[:, :, a] = R[:, : a + 1] @ tQ[: a + 1]
        if not stripped:
            tsqs[a] = tsq
            u = Yc @ qa / float(qa @ qa)
            if a > 0:
                u = u - TT @ ((TT.T @ u) / tsqs)
            U[:, a] = u
            TT[:, a] = t
            fitted[:, :, a] = TT[:, : a + 1] @ tQ[: a + 1]
    return _pls_out(B, Xmeans, Ymeans, TT, P, W, R, tQ, U, fitted, Yc, tsqs, float((Xc**2).sum()), stripped)


def oscorespls_fit(
    X: Array, Y: Array, ncomp: int, *, stripped: bool = False, tol: float = _EPS, maxit: int = 100
) -> MvrFit:
    """PLS regression with NIPALS and orthogonal scores, as ``pls:::oscorespls.fit``."""
    n, p = X.shape
    m = Y.shape[1]
    Xmeans = X.mean(axis=0)
    Ymeans = Y.mean(axis=0)
    Xc = X - Xmeans
    Yc = Y - Ymeans
    Xtot = float((Xc**2).sum())
    Yorig = Yc.copy()
    W = np.zeros((p, ncomp))
    P = np.zeros((p, ncomp))
    tQ = np.zeros((ncomp, m))
    TT = np.zeros((n, ncomp))
    U = np.zeros((n, ncomp))
    tsqs = np.zeros(ncomp)
    fitted = np.zeros((n, m, ncomp))
    E, F = Xc.copy(), Yc.copy()
    for a in range(ncomp):
        u = F[:, 0].copy() if m == 1 else F[:, int(np.argmax((F * F).sum(axis=0)))].copy()
        t_old = np.zeros(n)
        nit = 0
        while True:
            nit += 1
            w = E.T @ u
            w = w / np.sqrt(float(w @ w))
            t = E @ w
            tsq = float(t @ t)
            qa = F.T @ (t / tsq)
            if m == 1:
                break
            with np.errstate(divide="ignore", invalid="ignore"):
                change = np.abs((t - t_old) / t)
            if np.nansum(change) < tol:
                break
            u = F @ qa / float(qa @ qa)
            t_old = t
            if nit >= maxit:  # pragma: no cover - NIPALS converges fast on real data
                break
        pa = E.T @ (t / tsq)
        E = E - np.outer(t, pa)
        F = F - np.outer(t, qa)
        W[:, a], P[:, a], tQ[a] = w, pa, qa
        TT[:, a], U[:, a], tsqs[a] = t, u, tsq
        fitted[:, :, a] = TT[:, : a + 1] @ tQ[: a + 1]
    if ncomp == 1:
        R = W.copy()
    else:
        PW = P.T @ W
        R = W @ np.linalg.solve(np.triu(PW), np.eye(ncomp))
    B = np.zeros((p, m, ncomp))
    for a in range(ncomp):
        B[:, :, a] = R[:, : a + 1] @ tQ[: a + 1]
    return _pls_out(B, Xmeans, Ymeans, TT, P, W, R, tQ, U, fitted, Yorig, tsqs, Xtot, stripped)


def _pls_out(
    B: Array,
    Xmeans: Array,
    Ymeans: Array,
    TT: Array,
    P: Array,
    W: Array,
    R: Array,
    tQ: Array,
    U: Array,
    fitted: Array,
    Yc: Array,
    tsqs: Array,
    Xtot: float,
    stripped: bool,
) -> MvrFit:
    if not stripped:
        # Fixed signs: the largest loading weight of each component is positive.
        s = sign_flips(W)
        W, P, R, TT, U, tQ = W * s, P * s, R * s, TT * s, U * s, tQ * s[:, None]
    return MvrFit(
        coefficients=B,
        Xmeans=Xmeans,
        Ymeans=Ymeans,
        scores=TT,
        loadings=P,
        weights=W,
        projection=R,
        Yloadings=tQ.T,
        Yscores=U,
        fitted=fitted + Ymeans[None, :, None],
        residuals=Yc[:, :, None] - fitted,
        Xvar=(P * P).sum(axis=0) * tsqs,
        Xtotvar=Xtot,
    )


def simpls_fit(X: Array, Y: Array, ncomp: int, *, stripped: bool = False) -> MvrFit:
    """PLS regression with SIMPLS (de Jong, 1993), as ``pls:::simpls.fit``.

    Scores are scaled to length 1, as in R; there are no loading weights (``weights`` is None).
    """
    n, p = X.shape
    m = Y.shape[1]
    Xmeans = X.mean(axis=0)
    Ymeans = Y.mean(axis=0)
    Xc = X - Xmeans
    Yc = Y - Ymeans
    V = np.zeros((p, ncomp))
    R = np.zeros((p, ncomp))
    P = np.zeros((p, ncomp))
    tQ = np.zeros((ncomp, m))
    TT = np.zeros((n, ncomp))
    U = np.zeros((n, ncomp))
    B = np.zeros((p, m, ncomp))
    fitted = np.zeros((n, m, ncomp))
    S = Xc.T @ Yc
    for a in range(ncomp):
        if m == 1:
            q = np.ones(1)
        elif m < p:
            q = np.linalg.eigh(S.T @ S)[1][:, -1]
        else:
            q = S.T @ np.linalg.eigh(S @ S.T)[1][:, -1]
            q = q / np.sqrt(float(q @ q))
        r = S @ q
        t = Xc @ r
        t = t - t.mean()
        tnorm = np.sqrt(float(t @ t))
        t, r = t / tnorm, r / tnorm
        pa = Xc.T @ t
        qa = Yc.T @ t
        v = pa.copy()
        if a > 0:
            v = v - V[:, :a] @ (V[:, :a].T @ pa)
        v = v / np.sqrt(float(v @ v))
        S = S - np.outer(v, v @ S)
        R[:, a], tQ[a], V[:, a] = r, qa, v
        B[:, :, a] = R[:, : a + 1] @ tQ[: a + 1]
        if not stripped:
            u = Yc @ qa
            if a > 0:
                u = u - TT @ (TT.T @ u)
            P[:, a], TT[:, a], U[:, a] = pa, t, u
            fitted[:, :, a] = TT[:, : a + 1] @ tQ[: a + 1]
    if not stripped:
        sg = sign_flips(R)
        R, P, TT, U, tQ = R * sg, P * sg, TT * sg, U * sg, tQ * sg[:, None]
    return MvrFit(
        coefficients=B,
        Xmeans=Xmeans,
        Ymeans=Ymeans,
        scores=TT,
        loadings=P,
        weights=None,
        projection=R,
        Yloadings=tQ.T,
        Yscores=U,
        fitted=fitted + Ymeans[None, :, None],
        residuals=Yc[:, :, None] - fitted,
        Xvar=(P * P).sum(axis=0),
        Xtotvar=float((Xc**2).sum()),
    )


FITTERS = {"svdpc": svdpc_fit, "kernelpls": kernelpls_fit, "oscorespls": oscorespls_fit, "simpls": simpls_fit}


# ---------------------------------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------------------------------


def cv_segments(n: int, k: int, kind: str, rng: np.random.Generator | None = None) -> list[Array]:
    """Rows left out in each fold, laid out as ``pls::cvsegments`` (0-based indices).

    ``kind`` is "random", "consecutive" or "interleaved". Random folds use
    numpy's generator, so they differ from R's random folds but are laid out
    the same way.
    """
    if k > n:
        raise ValueError(
            f"Cannot make {k} folds from {n} rows; use at most {n} folds (cv={n} is leave-one-out)."
        )
    length = int(np.ceil(n / k))
    incomplete = k * length - n
    complete = k - incomplete
    idx = np.arange(n)
    if kind == "random":
        gen = rng if rng is not None else np.random.default_rng()
        filled = np.concatenate([gen.permutation(n).astype(float), np.full(incomplete, np.nan)])
        mat = filled.reshape(length, k)  # filled by row, as matrix(..., byrow = TRUE)
    elif kind == "interleaved":
        filled = np.concatenate([idx.astype(float), np.full(incomplete, np.nan)])
        mat = filled.reshape(length, k)
    elif kind == "consecutive":
        if complete < k:
            first = idx[: length * complete].astype(float).reshape(complete, length).T
            rest = idx[length * complete :].astype(float).reshape(incomplete, length - 1).T
            rest = np.vstack([rest, np.full((1, incomplete), np.nan)])
            mat = np.hstack([first, rest])
        else:
            mat = idx.astype(float).reshape(k, length).T
    else:
        raise ValueError(f"segments must be 'random', 'consecutive' or 'interleaved', not {kind!r}.")
    out = []
    for j in range(mat.shape[1]):
        col = mat[:, j]
        out.append(col[~np.isnan(col)].astype(int))
    return out


@dataclass
class CVResult:
    """Cross-validated predictions and error sums, as ``pls::mvrCv``."""

    pred: Array  # (n, m, ncomp)
    PRESS0: Array  # (m,)
    PRESS: Array  # (m, ncomp)
    adj: Array  # (m, ncomp), already divided by n^2
    segments: list[Array] = field(default_factory=list)
    ncomp: int = 0
    #: Coefficients of each fold's model, (p, m, ncomp, folds), on that fold's scaled X (as ``jackknife = TRUE``).
    coefficients: Array | None = None


def mvr_cv(
    X: Array,
    Y: Array,
    ncomp: int,
    *,
    method: str,
    scale: bool,
    segments: list[Array],
    keep_coefficients: bool = True,
) -> CVResult:
    """Cross-validate a PCR or PLS fit; X is on its original scale (scaling is redone in each fold)."""
    n = X.shape[0]
    m = Y.shape[1]
    ncomp = min(ncomp, n - max(len(s) for s in segments) - 1)
    if ncomp < 1:
        raise ValueError(
            "Too few rows for cross-validation: each training part needs at least 2 rows more than the "
            "number of components. Use cv='loo' or fewer folds."
        )
    fit_fn = FITTERS[method]
    adj = np.zeros((m, ncomp))
    pred_cv = np.zeros((n, m, ncomp))
    cv_coef = np.zeros((X.shape[1], m, ncomp, len(segments))) if keep_coefficients else None
    for i_seg, seg in enumerate(segments):
        train = np.setdiff1d(np.arange(n), seg)
        Xtr = X[train]
        sd = np.ones(X.shape[1])
        if scale:
            sd = np.sqrt(((Xtr - Xtr.mean(axis=0)) ** 2).sum(axis=0) / (len(train) - 1))
            sd = np.where(sd < _EPS, 1.0, sd)
            Xtr = Xtr / sd
        fit = fit_fn(Xtr, Y[train], ncomp, stripped=True)
        Xte = X / sd - fit.Xmeans
        pred = np.einsum("ij,jka->ika", Xte, fit.coefficients) + fit.Ymeans[None, :, None]
        adj += len(seg) * ((pred - Y[:, :, None]) ** 2).sum(axis=0)
        pred_cv[seg] = pred[seg]
        if cv_coef is not None:
            cv_coef[:, :, :, i_seg] = fit.coefficients
    var_y = Y.var(axis=0, ddof=1)
    PRESS0 = var_y * n**2 / (n - 1)
    PRESS = ((pred_cv - Y[:, :, None]) ** 2).sum(axis=0)
    return CVResult(
        pred=pred_cv,
        PRESS0=PRESS0,
        PRESS=PRESS,
        adj=adj / n**2,
        segments=segments,
        ncomp=ncomp,
        coefficients=cv_coef,
    )


def jackknife_sd(cv_coefficients: Array, a: int) -> Array:
    """Jackknife standard deviation of the coefficients with ``a`` components, as ``pls::var.jack``.

    Martens and Martens (2000): (folds - 1) times the mean squared deviation of the fold coefficients
    from their mean. Returns an array (p, m).
    """
    B = cv_coefficients[:, :, a - 1, :]
    nseg = B.shape[2]
    cent = B.mean(axis=2, keepdims=True)
    return np.asarray(np.sqrt((nseg - 1) * ((B - cent) ** 2).mean(axis=2)))


def select_onesigma(y: Array, cv_pred: Array, rmsep_cv: Array) -> tuple[int, int, Array]:
    """``pls::selectNcomp(method = "onesigma")`` for one response.

    ``cv_pred`` is (n, ncomp) and ``rmsep_cv`` has ncomp + 1 values (0 components first).
    Returns (selected, number at the minimum, standard error of each RMSEP).
    """
    n = y.size
    best = int(np.argmin(rmsep_cv))
    loo_mean = (y.sum() - y) / (n - 1)
    resid = np.column_stack([y - loo_mean, cv_pred - y[:, None]])
    se = resid.std(axis=0, ddof=1) / np.sqrt(n)
    uls = rmsep_cv - se
    selected = int(np.min(np.nonzero(uls < rmsep_cv[best])[0]))
    return selected, best, se


def randomization_pvalue(resid_new: Array, resid_ref: Array, signs: Array) -> float:
    """One-sided sign-flip test of van der Voet (1994), as ``pls:::randomiz.test``.

    ``signs`` is an (n, nperm) matrix of +1/-1.
    """
    d = resid_new**2 - resid_ref**2
    md = d.mean()
    mdsigns = (d[:, None] * signs).mean(axis=0)
    count = int((mdsigns >= md).sum())
    return (count + 0.5) / (signs.shape[1] + 1)


def select_randomization(
    y: Array,
    cv_pred: Array,
    rmsep_cv: Array,
    *,
    nperm: int = 999,
    alpha: float = 0.01,
    rng: np.random.Generator | None = None,
    signs: list[Array] | None = None,
) -> tuple[int, Array]:
    """``pls::selectNcomp(method = "randomization")`` for one response; returns (selected, p-values).

    Each smaller model is compared with the best one using its own random signs, as in R. ``signs``
    (one (n, nperm) matrix of +1/-1 per comparison) replaces the random draws, for exact checks.
    """
    n = y.size
    best = int(np.argmin(rmsep_cv))
    loo_mean = (y.sum() - y) / (n - 1)
    resid = np.column_stack([y - loo_mean, cv_pred - y[:, None]])
    if signs is None:
        gen = rng if rng is not None else np.random.default_rng()
        signs = [np.round(gen.random((n, nperm))) * 2 - 1 for _ in range(best)]
    pvals = np.array([randomization_pvalue(resid[:, i], resid[:, best], signs[i]) for i in range(best)])
    idx = np.nonzero(pvals > alpha)[0]
    selected = int(min([*idx.tolist(), best]))
    return selected, pvals


# ---------------------------------------------------------------------------------------------------
# VIP and collinearity
# ---------------------------------------------------------------------------------------------------


def vip(weights: Array, Yloadings: Array, scores: Array, ncomp: int) -> Array:
    """Variable importance in projection (Wold et al., 1993), as ``plsVarSel::VIP``.

    VIP_j = sqrt(p * sum_a SS_a * (w_ja / ||w_a||)^2 / sum_a SS_a), where SS_a
    is the part of the outcome(s) explained by component a: the sum over
    outcomes of q_ka^2 times t_a't_a.
    """
    p = weights.shape[0]
    W = weights[:, :ncomp]
    WW = W**2 / (W**2).sum(axis=0)
    Q2 = (Yloadings[:, :ncomp] ** 2).sum(axis=0)
    ss = Q2 * (scores[:, :ncomp] ** 2).sum(axis=0)
    return np.asarray(np.sqrt(p * (WW * ss).sum(axis=1) / ss.sum()))


def vifs(X: Array) -> Array | None:
    """Variance inflation factor of each column (diagonal of the inverse correlation matrix)."""
    n, p = X.shape
    if p < 2 or n <= p + 1:
        return None
    sd = X.std(axis=0, ddof=1)
    if np.any(sd < _EPS):
        return None
    C = np.corrcoef(X, rowvar=False)
    if np.linalg.cond(C) > 1e12:
        return np.full(p, np.inf)
    return np.asarray(np.diag(np.linalg.inv(C)))


def condition_number(X: Array) -> float:
    """Condition number of the correlation matrix: sqrt(largest / smallest eigenvalue)."""
    if X.shape[1] < 2:
        return 1.0
    sd = X.std(axis=0, ddof=1)
    Z = (X - X.mean(axis=0)) / np.where(sd < _EPS, 1.0, sd)
    s = np.linalg.svd(Z, compute_uv=False)
    smallest = s[min(X.shape) - 1] if X.shape[0] > X.shape[1] else 0.0
    return float("inf") if smallest <= _EPS * s[0] else float(s[0] / smallest)


# ---------------------------------------------------------------------------------------------------
# Rotation of component loadings
# ---------------------------------------------------------------------------------------------------


def varimax(x: Array, normalize: bool = True, eps: float = 1e-5) -> tuple[Array, Array]:
    """Varimax rotation (Kaiser, 1958), as ``stats::varimax``; returns (rotated loadings, rotation matrix)."""
    nc = x.shape[1]
    if nc < 2:
        return x.copy(), np.eye(nc)
    sc = np.sqrt((x**2).sum(axis=1)) if normalize else np.ones(x.shape[0])
    z0 = x / sc[:, None]
    p = z0.shape[0]
    TT = np.eye(nc)
    d = 0.0
    for _ in range(1000):
        z = z0 @ TT
        B = z0.T @ (z**3 - z @ np.diag((z**2).sum(axis=0)) / p)
        u, s, vt = np.linalg.svd(B)
        TT = u @ vt
        dpast = d
        d = float(s.sum())
        if d < dpast * (1 + eps):
            break
    return (z0 @ TT) * sc[:, None], TT


def promax(x: Array, m: int = 4) -> tuple[Array, Array]:
    """Promax rotation (Hendrickson & White, 1964), as ``stats::promax``; returns (pattern loadings, rotmat)."""
    if x.shape[1] < 2:
        return x.copy(), np.eye(x.shape[1])
    xv, rot = varimax(x)
    Q = xv * np.abs(xv) ** (m - 1)
    U = np.linalg.lstsq(xv, Q, rcond=None)[0]
    d = np.diag(np.linalg.inv(U.T @ U))
    U = U @ np.diag(np.sqrt(d))
    return xv @ U, rot @ U
