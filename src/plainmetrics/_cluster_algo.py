"""Number-crunching for cluster analysis (numpy and scipy only).

Each function follows a published algorithm or the R code named in its
docstring, so results can be checked against R 4.3.3 (``stats``) and the
``cluster`` package 2.1.6.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

DIST_METRICS = ("euclidean", "manhattan", "maximum", "correlation", "mahalanobis", "gower")
LINKAGES = ("ward.D2", "ward.D", "complete", "average", "single", "mcquitty", "median", "centroid")
_IOPT = {
    "ward.D": 1,
    "single": 2,
    "complete": 3,
    "average": 4,
    "mcquitty": 5,
    "median": 6,
    "centroid": 7,
    "ward.D2": 8,
}


# ---------------------------------------------------------------------------------------------------
# Distances
# ---------------------------------------------------------------------------------------------------


def _whitener(data: np.ndarray) -> np.ndarray:
    """Matrix W with (x W)(x W)' giving Mahalanobis distances for the covariance of ``data``."""
    cov = np.atleast_2d(np.cov(data, rowvar=False))
    vals, vecs = np.linalg.eigh(cov)
    if vals.min() <= 1e-12 * max(1.0, float(vals.max())):
        raise ValueError(
            "The Mahalanobis distance needs variables that are not exact combinations of each other "
            "(their covariance matrix is singular). Drop a redundant variable first."
        )
    return np.asarray(vecs / np.sqrt(vals))


def cross_distances(a: np.ndarray, b: np.ndarray, metric: str, data: np.ndarray) -> np.ndarray:
    """Distances from rows of ``a`` to rows of ``b``; Mahalanobis uses the covariance of ``data``."""
    if metric == "mahalanobis":
        w = _whitener(data)
        return np.asarray(distance_matrix(np.vstack([a @ w, b @ w]), "euclidean")[: len(a), len(a) :])
    return np.asarray(distance_matrix(np.vstack([a, b]), metric)[: len(a), len(a) :])


def distance_matrix(x: np.ndarray, metric: str = "euclidean") -> np.ndarray:
    """Square matrix of distances between rows, as R's ``dist()`` gives them.

    ``"maximum"`` is the largest absolute difference (Chebyshev) and
    ``"correlation"`` is ``1 - r`` between rows (factoextra ``get_dist(method = "pearson")``).
    """
    x = np.asarray(x, dtype=float)
    if metric == "mahalanobis":
        # sqrt((x_i - x_j)' S^-1 (x_i - x_j)) with S the covariance of all rows, as R's
        # sqrt(mahalanobis(x, x[i, ], cov(x))); computed as Euclidean distance after whitening.
        return squareform(pdist(x @ _whitener(x), metric="euclidean"))
    name = {"euclidean": "euclidean", "manhattan": "cityblock", "maximum": "chebyshev"}.get(metric)
    if metric == "correlation":
        name = "correlation"
    if name is None:
        raise ValueError(f"metric must be one of {DIST_METRICS[:-1]} for numeric data; got {metric!r}.")
    return squareform(pdist(x, metric=name))


@dataclass
class GowerSpec:
    """How each column enters the Gower distance (as ``cluster::daisy(metric = "gower")``)."""

    kinds: dict[str, str]
    ranges: dict[str, float]
    levels: dict[str, list[object]]


def gower_spec(df: pd.DataFrame) -> GowerSpec:
    """Column kinds: numeric ("interval"), ordered categorical ("ordinal") or other ("nominal")."""
    kinds: dict[str, str] = {}
    ranges: dict[str, float] = {}
    levels: dict[str, list[object]] = {}
    for col in df.columns:
        s = df[col]
        if isinstance(s.dtype, pd.CategoricalDtype) and s.cat.ordered:
            kinds[col] = "ordinal"
            levels[col] = list(s.cat.categories)
            codes = s.cat.codes.to_numpy(dtype=float)
            codes = codes[codes >= 0] + 1
            ranges[col] = float(codes.max() - codes.min()) if codes.size else 0.0
        elif pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            kinds[col] = "interval"
            v = s.to_numpy(dtype=float)
            v = v[np.isfinite(v)]
            ranges[col] = float(v.max() - v.min()) if v.size else 0.0
        else:
            kinds[col] = "nominal"
    return GowerSpec(kinds=kinds, ranges=ranges, levels=levels)


def _gower_columns(df: pd.DataFrame, spec: GowerSpec) -> list[tuple[str, np.ndarray]]:
    out: list[tuple[str, np.ndarray]] = []
    for col, kind in spec.kinds.items():
        s = df[col]
        if kind == "ordinal":
            cat = pd.Categorical(s, categories=spec.levels[col], ordered=True)
            v = cat.codes.astype(float) + 1
            v[cat.codes < 0] = np.nan
            out.append((kind, v))
        elif kind == "interval":
            out.append((kind, s.to_numpy(dtype=float)))
        else:
            codes, _ = pd.factorize(s.astype("object"), sort=True)
            v = codes.astype(float)
            v[codes < 0] = np.nan
            out.append((kind, v))
    return out


def gower_matrix(
    df: pd.DataFrame, spec: GowerSpec | None = None, other: pd.DataFrame | None = None
) -> np.ndarray:
    """Gower distance between rows of ``df`` (or between ``other`` and ``df``).

    Matches ``cluster::daisy(x, metric = "gower")``: numeric columns use
    ``|x - y| / range``, ordered factors use their level numbers the same
    way, and other columns count 0 when equal and 1 when not. Missing values
    drop that column from the average for that pair.
    """
    spec = spec or gower_spec(df)
    cols = _gower_columns(df, spec)
    rows = cols if other is None else _gower_columns(other, spec)
    n_a = len(rows[0][1]) if rows else 0
    n_b = len(cols[0][1]) if cols else 0
    num = np.zeros((n_a, n_b))
    den = np.zeros((n_a, n_b))
    for (kind, vb), (_, va), col in zip(cols, rows, spec.kinds, strict=True):
        ok = np.isfinite(va)[:, None] & np.isfinite(vb)[None, :]
        diff = np.abs(va[:, None] - vb[None, :])
        if kind == "nominal":
            d = (diff > 0).astype(float)
        else:
            rng = spec.ranges[col]
            d = diff / rng if rng > 0 else np.zeros_like(diff)
        num += np.where(ok, d, 0.0)
        den += ok
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    return out


# ---------------------------------------------------------------------------------------------------
# k-means
# ---------------------------------------------------------------------------------------------------


@dataclass
class KMeansRun:
    labels: np.ndarray
    centers: np.ndarray
    sse: float
    iterations: int
    converged: bool


def _sq_dist(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    d = (x * x).sum(1)[:, None] - 2 * x @ c.T + (c * c).sum(1)[None, :]
    return np.maximum(d, 0.0)


def _init_centers(x: np.ndarray, k: int, rng: np.random.Generator, init: str) -> np.ndarray:
    n = x.shape[0]
    if init == "random":
        # As R's kmeans(): k distinct rows picked at random.
        return x[rng.choice(n, size=k, replace=False)].copy()
    # k-means++ (Arthur & Vassilvitskii, 2007).
    centers = [x[rng.integers(n)]]
    d2 = _sq_dist(x, np.asarray(centers))[:, 0]
    for _ in range(1, k):
        total = d2.sum()
        idx = int(rng.integers(n)) if total <= 0 else int(rng.choice(n, p=d2 / total))
        centers.append(x[idx])
        d2 = np.minimum(d2, _sq_dist(x, x[idx : idx + 1])[:, 0])
    return np.asarray(centers, dtype=float)


def _centers_of(x: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    counts = np.bincount(labels, minlength=k).astype(float)
    sums = np.zeros((k, x.shape[1]))
    np.add.at(sums, labels, x)
    return sums / np.maximum(counts, 1)[:, None]


def _lloyd(x: np.ndarray, centers: np.ndarray, max_iter: int) -> tuple[np.ndarray, np.ndarray, int, bool]:
    k = centers.shape[0]
    labels = np.full(x.shape[0], -1)
    for it in range(1, max_iter + 1):
        d = _sq_dist(x, centers)
        new = d.argmin(1)
        counts = np.bincount(new, minlength=k)
        if (counts == 0).any():
            # An empty cluster takes the row farthest from its centre.
            far = np.argsort(-d[np.arange(len(new)), new])
            for j, row in zip(np.flatnonzero(counts == 0), far, strict=False):
                new[row] = j
        if np.array_equal(new, labels):
            return labels, centers, it, True
        labels = new
        centers = _centers_of(x, labels, k)
    return labels, centers, max_iter, False


def _transfer(x: np.ndarray, labels: np.ndarray, k: int, max_moves: int) -> tuple[np.ndarray, np.ndarray]:
    """Hartigan's single-row transfers: move a row when that lowers the total within-cluster SS.

    Moving row i from cluster a (size n_a) to b (size n_b) changes the total
    within SS by ``n_b/(n_b+1) |x - c_b|^2 - n_a/(n_a-1) |x - c_a|^2``
    (Hartigan & Wong, 1979). We repeat the best move until none helps, which is
    the stopping rule of R's Hartigan-Wong algorithm.
    """
    labels = labels.copy()
    counts = np.bincount(labels, minlength=k).astype(float)
    centers = _centers_of(x, labels, k)
    idx = np.arange(x.shape[0])
    for _ in range(max_moves):
        d = _sq_dist(x, centers)
        n_own = counts[labels]
        remove = np.where(n_own > 1, n_own / np.maximum(n_own - 1, 1) * d[idx, labels], -np.inf)
        add = counts[None, :] / (counts[None, :] + 1) * d
        add[idx, labels] = np.inf
        best = add.argmin(1)
        gain = remove - add[idx, best]
        i = int(gain.argmax())
        if gain[i] <= 1e-12 * max(1.0, float(d[idx, labels].sum())):
            break
        a, b = labels[i], best[i]
        centers[a] = (centers[a] * counts[a] - x[i]) / (counts[a] - 1)
        centers[b] = (centers[b] * counts[b] + x[i]) / (counts[b] + 1)
        counts[a] -= 1
        counts[b] += 1
        labels[i] = b
    return labels, _centers_of(x, labels, k)


def kmeans_once(
    x: np.ndarray, k: int, rng: np.random.Generator, *, algorithm: str, init: str, max_iter: int
) -> KMeansRun:
    centers = _init_centers(x, k, rng, init)
    labels, centers, it, conv = _lloyd(x, centers, max_iter)
    if algorithm == "hartigan-wong":
        labels, centers = _transfer(x, labels, k, max_moves=50 * x.shape[0])
    sse = float(((x - centers[labels]) ** 2).sum())
    return KMeansRun(labels=labels, centers=centers, sse=sse, iterations=it, converged=conv)


def kmeans_best(
    x: np.ndarray,
    k: int,
    rng: np.random.Generator,
    *,
    n_init: int,
    algorithm: str,
    init: str,
    max_iter: int,
) -> tuple[KMeansRun, list[float]]:
    """Best of ``n_init`` starts (lowest total within SS), and the SS of every start."""
    best: KMeansRun | None = None
    all_sse: list[float] = []
    for _ in range(n_init):
        run = kmeans_once(x, k, rng, algorithm=algorithm, init=init, max_iter=max_iter)
        all_sse.append(run.sse)
        if best is None or run.sse < best.sse - 1e-10 * max(1.0, abs(best.sse)):
            best = run
    assert best is not None  # noqa: S101 - n_init >= 1 is checked by the caller
    return best, all_sse


# ---------------------------------------------------------------------------------------------------
# Hierarchical clustering (port of R's stats:::hclust Fortran, F. Murtagh)
# ---------------------------------------------------------------------------------------------------


@dataclass
class HclustTree:
    merge: np.ndarray  # (n-1, 2), R coding: negative = single row, positive = earlier merge (1-based)
    height: np.ndarray
    order: np.ndarray  # 0-based row order of the dendrogram leaves


def hclust(d: np.ndarray, method: str) -> HclustTree:
    """Agglomerative clustering exactly as R's ``hclust(d, method)``.

    A direct port of the nearest-neighbour Fortran in R's stats package
    (Murtagh 1986, with the ward.D2 change of 2014), including how ties are
    broken, so merge order, heights and ``cutree`` groups match R.
    """
    iopt = _IOPT[method]
    n = d.shape[0]
    diss = np.array(d, dtype=float, copy=True)
    if iopt == 8:
        diss = diss * diss
    big = np.inf
    np.fill_diagonal(diss, big)
    flag = np.ones(n, dtype=bool)
    membr = np.ones(n)
    nn = np.zeros(n, dtype=int)
    disnn = np.full(n, big)
    for i in range(n - 1):
        row = diss[i, i + 1 :]
        j = int(np.argmin(row))
        nn[i] = i + 1 + j
        disnn[i] = row[j]
    ia = np.zeros(n - 1, dtype=int)
    ib = np.zeros(n - 1, dtype=int)
    crit = np.zeros(n - 1)
    is_ward = iopt in (1, 8)
    for step in range(n - 1):
        cand = np.where(flag[: n - 1], disnn[: n - 1], big)
        im = int(np.argmin(cand))
        dmin = cand[im]
        jm = int(nn[im])
        i2, j2 = min(im, jm), max(im, jm)
        ia[step], ib[step] = i2, j2
        crit[step] = np.sqrt(dmin) if iopt == 8 else dmin
        flag[j2] = False
        ks = np.flatnonzero(flag)
        ks = ks[ks != i2]
        d12 = diss[i2, j2]
        di, dj = diss[i2, ks], diss[j2, ks]
        mi, mj, mk = membr[i2], membr[j2], membr[ks]
        if is_ward:
            new = ((mi + mk) * di + (mj + mk) * dj - mk * d12) / (mi + mj + mk)
        elif iopt == 2:
            new = np.minimum(di, dj)
        elif iopt == 3:
            new = np.maximum(di, dj)
        elif iopt == 4:
            new = (mi * di + mj * dj) / (mi + mj)
        elif iopt == 5:
            new = (di + dj) / 2
        elif iopt == 6:
            new = ((di + dj) - d12 / 2) / 2
        else:
            new = (mi * di + mj * dj - mi * mj * d12 / (mi + mj)) / (mi + mj)
        diss[i2, ks] = new
        diss[ks, i2] = new
        diss[j2, :] = big
        diss[:, j2] = big
        right = ks > i2
        if right.any():
            r = int(np.argmin(new[right]))
            dmin_new, jj = float(new[right][r]), int(ks[right][r])
        else:
            dmin_new, jj = big, int(nn[i2])
        left = ~right
        kl = ks[left]
        better = new[left] < disnn[kl]
        disnn[kl[better]] = new[left][better]
        nn[kl[better]] = i2
        membr[i2] += membr[j2]
        disnn[i2] = dmin_new
        nn[i2] = jj
        for ii in np.flatnonzero(flag[: n - 1] & ((nn[: n - 1] == i2) | (nn[: n - 1] == j2))):
            i = int(ii)
            row = diss[i, i + 1 :]
            if row.size == 0:
                continue
            j = int(np.argmin(row))
            if np.isfinite(row[j]):
                nn[i] = i + 1 + j
                disnn[i] = row[j]
            else:
                disnn[i] = big
    merge, order = _hcass2(n, ia + 1, ib + 1)
    return HclustTree(merge=merge, height=crit, order=order)


def _hcass2(n: int, ia: np.ndarray, ib: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """R's HCASS2: merge matrix in R's coding and the leaf order (port of the Fortran)."""
    iia = ia.astype(int).copy()
    iib = ib.astype(int).copy()
    for i in range(n - 2):
        k = min(ia[i], ib[i])
        for j in range(i + 1, n - 1):
            if ia[j] == k:
                iia[j] = -(i + 1)
            if ib[j] == k:
                iib[j] = -(i + 1)
    iia = -iia
    iib = -iib
    for i in range(n - 1):
        if iia[i] > 0 and iib[i] < 0:
            iia[i], iib[i] = iib[i], iia[i]
        if iia[i] > 0 and iib[i] > 0:
            iia[i], iib[i] = min(iia[i], iib[i]), max(iia[i], iib[i])
    order = [int(iia[n - 2]), int(iib[n - 2])]
    for i in range(n - 2, 0, -1):
        j = order.index(i)
        order[j : j + 1] = [int(iia[i - 1]), int(iib[i - 1])]
    merge = np.column_stack([iia, iib])
    return merge, np.asarray([-o - 1 for o in order], dtype=int)


def cutree(merge: np.ndarray, k: int) -> np.ndarray:
    """Groups 1..k from the first ``n - k`` merges, numbered by first appearance (as R's ``cutree``)."""
    n = merge.shape[0] + 1
    parent = np.arange(n)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = int(parent[a])
        return a

    first_row: dict[int, int] = {}
    for step in range(n - k):
        rows = []
        for m in merge[step]:
            rows.append(-int(m) - 1 if m < 0 else first_row[int(m)])
        ra, rb = find(rows[0]), find(rows[1])
        parent[rb] = ra
        first_row[step + 1] = rows[0]
    roots = np.array([find(i) for i in range(n)])
    labels = np.zeros(n, dtype=int)
    seen: dict[int, int] = {}
    for i, r in enumerate(roots):
        if r not in seen:
            seen[int(r)] = len(seen) + 1
        labels[i] = seen[int(r)]
    return labels


def to_scipy_linkage(merge: np.ndarray, height: np.ndarray) -> np.ndarray:
    """The tree in scipy's linkage format (for scipy's dendrogram and cophenet)."""
    n = merge.shape[0] + 1
    z = np.zeros((n - 1, 4))
    size = np.ones(2 * n - 1)
    for i, (a, b) in enumerate(merge):
        ia = -a - 1 if a < 0 else n + a - 1
        ib = -b - 1 if b < 0 else n + b - 1
        size[n + i] = size[ia] + size[ib]
        z[i] = [ia, ib, height[i], size[n + i]]
    return z


def cophenetic_matrix(merge: np.ndarray, height: np.ndarray) -> np.ndarray:
    """Height at which each pair of rows first joins the same cluster (R's ``cophenetic()``)."""
    n = merge.shape[0] + 1
    members: dict[int, list[int]] = {}
    out = np.zeros((n, n))
    for i, (a, b) in enumerate(merge):
        left = [-int(a) - 1] if a < 0 else members.pop(int(a))
        right = [-int(b) - 1] if b < 0 else members.pop(int(b))
        out[np.ix_(left, right)] = height[i]
        out[np.ix_(right, left)] = height[i]
        members[i + 1] = left + right
    return out


def agglomerative_coefficient(merge: np.ndarray, height: np.ndarray) -> float:
    """``cluster::coef.hclust``: 1 - sum(singletons merged x height) / max(height) / n."""
    n = merge.shape[0] + 1
    singles = (merge < 0).sum(1)
    return float(1 - (singles * height).sum() / height.max() / n)


# ---------------------------------------------------------------------------------------------------
# PAM (port of cluster::pam's BUILD and original SWAP, pamonce = 0)
# ---------------------------------------------------------------------------------------------------


@dataclass
class PamRun:
    medoids: np.ndarray  # 0-based row numbers, in cluster order 1..k
    labels: np.ndarray  # 1..k, numbered by first appearance
    objective_build: float
    objective_swap: float
    swaps: int


def pam(d: np.ndarray, k: int, medoids: np.ndarray | None = None, do_swap: bool = True) -> PamRun:
    """Partitioning around medoids, as ``cluster::pam(diss, k)`` (Kaufman & Rousseeuw, 1990, ch. 2)."""
    n = d.shape[0]
    s = float(d.max()) * 1.1 + 1.0
    is_med = np.zeros(n, dtype=bool)
    dysma = np.full(n, s)
    if medoids is not None:
        is_med[np.asarray(medoids, dtype=int)] = True
        dysma = d[is_med].min(0)
    else:
        for _ in range(k):
            gain = np.maximum(dysma[None, :] - d, 0.0).sum(1)
            gain[is_med] = -np.inf
            # R keeps the last of tied candidates ("ammax <= beter[i]").
            best = n - 1 - int(np.argmax(gain[::-1]))
            is_med[best] = True
            dysma = np.minimum(dysma, d[best])
    obj_build = float(dysma.sum() / n)
    sky = float(dysma.sum())
    swaps = 0
    if do_swap and (k > 1 or medoids is not None):
        eps = 16 * np.finfo(float).eps
        while True:
            med = np.flatnonzero(is_med)
            dm = d[med]  # (k, n)
            order = np.argsort(dm, axis=0, kind="stable")
            big = np.vstack([dm, np.full((1, n), s)])
            first = np.take_along_axis(big, order[:1], 0)[0] if len(med) else np.full(n, s)
            second = np.take_along_axis(big, order[1:2], 0)[0] if len(med) > 1 else np.full(n, s)
            dz_base = np.minimum(d - first[None, :], 0.0)  # rows: candidate h
            corr = np.minimum(second[None, :], d) - first[None, :] - dz_base
            is_first = dm == first[None, :]  # (k, n)
            cand = np.flatnonzero(~is_med)
            t = dz_base[cand].sum(1)[None, :] + is_first.astype(float) @ corr[cand].T  # (k, h)
            flat = t.T.ravel()  # h outer, medoid inner, as R loops
            pos = int(np.argmin(flat))
            dzsky = float(flat[pos])
            if not dzsky < -eps * abs(sky):
                break
            h = cand[pos // len(med)]
            i = med[pos % len(med)]
            is_med[h] = True
            is_med[i] = False
            sky += dzsky
            swaps += 1
        med = np.flatnonzero(is_med)
        sky = float(d[med].min(0).sum())
    med = np.flatnonzero(is_med)
    nearest = med[d[med].argmin(0)]
    nearest[med] = med
    labels = np.zeros(n, dtype=int)
    number: dict[int, int] = {}
    for j, m in enumerate(nearest):
        if int(m) not in number:
            number[int(m)] = len(number) + 1
        labels[j] = number[int(m)]
    medoids_out = np.array(sorted(number, key=lambda m: number[m]), dtype=int)
    return PamRun(
        medoids=medoids_out, labels=labels, objective_build=obj_build, objective_swap=sky / n, swaps=swaps
    )


# ---------------------------------------------------------------------------------------------------
# Quality measures
# ---------------------------------------------------------------------------------------------------


def silhouette(d: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Silhouette width and neighbour cluster of each row (Rousseeuw, 1987; ``cluster::silhouette``).

    ``labels`` are 1..k. A row alone in its cluster gets width 0, as in R.
    """
    ks = np.unique(labels)
    onehot = (labels[:, None] == ks[None, :]).astype(float)
    sizes = onehot.sum(0)
    sums = d @ onehot  # (n, k)
    own = np.searchsorted(ks, labels)
    n_own = sizes[own]
    a = np.where(n_own > 1, sums[np.arange(len(labels)), own] / np.maximum(n_own - 1, 1), 0.0)
    mean_other = sums / sizes[None, :]
    mean_other[np.arange(len(labels)), own] = np.inf
    nb = mean_other.argmin(1)
    b = mean_other[np.arange(len(labels)), nb]
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.where(n_own > 1, (b - a) / np.maximum(a, b), 0.0)
    s = np.nan_to_num(s, nan=0.0)
    return s, ks[nb]


def within_ss(x: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Within-cluster sum of squares per cluster (1..k) and the cluster centroids."""
    ks = np.unique(labels)
    cents = np.vstack([x[labels == c].mean(0) for c in ks])
    wss = np.array([((x[labels == c] - cents[i]) ** 2).sum() for i, c in enumerate(ks)])
    return wss, cents


def calinski_harabasz(x: np.ndarray, labels: np.ndarray) -> float:
    """(between SS / (k - 1)) / (within SS / (n - k)) (Calinski & Harabasz, 1974)."""
    n = x.shape[0]
    k = len(np.unique(labels))
    wss, _ = within_ss(x, labels)
    tss = float(((x - x.mean(0)) ** 2).sum())
    w = float(wss.sum())
    if k < 2 or w <= 0:
        return float("nan")
    return ((tss - w) / (k - 1)) / (w / (n - k))


def davies_bouldin(x: np.ndarray, labels: np.ndarray) -> float:
    """Average over clusters of the worst (s_i + s_j) / d(c_i, c_j) (Davies & Bouldin, 1979)."""
    ks = np.unique(labels)
    cents = np.vstack([x[labels == c].mean(0) for c in ks])
    spread = np.array([np.sqrt(((x[labels == c] - cents[i]) ** 2).sum(1)).mean() for i, c in enumerate(ks)])
    dc = squareform(pdist(cents))
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (spread[:, None] + spread[None, :]) / dc
    np.fill_diagonal(r, -np.inf)
    r = np.where(np.isfinite(r), r, -np.inf)
    return float(np.max(r, axis=1).mean())


def adjusted_rand(a: np.ndarray, b: np.ndarray) -> float:
    """Adjusted Rand index of two labelings (Hubert & Arabie, 1985): 1 = same groups, about 0 = chance."""
    _, ia = np.unique(a, return_inverse=True)
    _, ib = np.unique(b, return_inverse=True)
    table = np.zeros((int(np.max(ia)) + 1, int(np.max(ib)) + 1))
    np.add.at(table, (ia, ib), 1)

    def c2(v: np.ndarray) -> float:
        return float((v * (v - 1) / 2).sum())

    n = len(a)
    index = c2(table)
    ra, rb = c2(table.sum(1)), c2(table.sum(0))
    expected = ra * rb / (n * (n - 1) / 2)
    top = (ra + rb) / 2
    if top == expected:
        return 1.0
    return (index - expected) / (top - expected)


def gap_wk(x: np.ndarray, labels: np.ndarray, d_power: float) -> float:
    """W_k of ``cluster::clusGap``: 0.5 * sum over clusters of sum(dist^d_power) / n_r."""
    total = 0.0
    for c in np.unique(labels):
        xs = x[labels == c]
        if xs.shape[0] > 1:
            total += float((pdist(xs) ** d_power).sum() / xs.shape[0])
    return 0.5 * total


def max_se(f: np.ndarray, se: np.ndarray, method: str = "firstSEmax", se_factor: float = 1.0) -> int:
    """Number of clusters picked from the gap curve, as ``cluster::maxSE`` (returns k, 1-based)."""
    big_k = len(f)
    fse = se_factor * se
    decr = np.diff(f) <= 0
    if method == "firstmax":
        return int(np.argmax(decr)) + 1 if decr.any() else big_k
    if method == "globalmax":
        return int(np.argmax(f)) + 1
    if method == "Tibs2001SEmax":
        g_s = f - fse
        mp = f[:-1] >= g_s[1:]
        return int(np.argmax(mp)) + 1 if mp.any() else big_k
    if method == "firstSEmax":
        nc = int(np.argmax(decr)) + 1 if decr.any() else big_k
    else:  # globalSEmax
        nc = int(np.argmax(f)) + 1
    mp = f[: nc - 1] >= f[nc - 1] - fse[nc - 1]
    return int(np.flatnonzero(mp)[0]) + 1 if mp.any() else nc


def knee(ks: np.ndarray, values: np.ndarray) -> int:
    """The elbow of a falling curve: the point farthest below the straight line from first to last.

    Both axes are first scaled to 0-1 (the idea of Satopaa et al., 2011).
    """
    if len(ks) < 3:
        return int(ks[0])
    x = (ks - ks.min()) / (ks.max() - ks.min())
    span = values.max() - values.min()
    y = (values - values.min()) / span if span > 0 else np.zeros_like(values)
    line = y[0] + (y[-1] - y[0]) * x
    return int(ks[int(np.argmax(line - y))])
