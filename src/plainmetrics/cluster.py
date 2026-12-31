"""Cluster analysis: k-means, hierarchical clustering and PAM (k-medoids), explained.

Cluster analysis sorts rows (people, firms, regions) into groups whose
members are alike on the variables you choose. There is no outcome
variable: the groups are found from the data.

>>> import plainmetrics as pm
>>> df = pm.datasets.load("usarrests")
>>> fit = pm.kmeans(df, k=4, columns=["Murder", "Assault", "UrbanPop", "Rape"], seed=1)  # doctest: +SKIP
>>> print(fit)  # doctest: +SKIP

Numbers are checked against R 4.3.3: ``stats::kmeans``, ``hclust``,
``cutree`` and ``cophenetic``, and the ``cluster`` package 2.1.6 (``pam``,
``silhouette``, ``clusGap``, ``maxSE``, ``daisy`` and the agglomerative
coefficient).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from . import _cluster_algo as A
from ._advice_core import CITE, SOURCES, Msg, join
from ._methods_core import MethodReport, Section, Text, bi_result, pick, register_advice
from ._result import Result, format_number

__all__ = [
    "ClusterResult",
    "ChooseKResult",
    "kmeans",
    "hierarchical",
    "pam",
    "choose_k",
    "plot_elbow",
    "plot_silhouette",
    "plot_dendrogram",
    "plot_clusters",
    "plot_gap",
    "plot_profiles",
]

KMEANS_ALGORITHMS = ("hartigan-wong", "lloyd")
INITS = ("k-means++", "random")
GAP_METHODS = ("firstSEmax", "Tibs2001SEmax", "globalSEmax", "firstmax", "globalmax")
SPACES = ("scaledPCA", "original")
#: Above this many rows, silhouette widths of k-means use a random sample of rows (they need all pairs).
SILHOUETTE_MAX_ROWS = 5000
#: Most rows for PAM and hierarchical clustering, which keep all pairwise distances in memory
#: (10,000 rows take about 800 MB).
MAX_DISTANCE_ROWS = 10000
#: Rows used by the outlier comparison of k-means with PAM (PAM needs all pairs of rows).
PAM_COMPARE_MAX_ROWS = 2000

_REFS = {
    "kaufman_rousseeuw": (
        "Kaufman, L., & Rousseeuw, P. J. (1990). Finding Groups in Data: An Introduction to Cluster Analysis. "
        "Wiley.",
        "Kaufman & Rousseeuw, 1990",
    ),
    "rousseeuw1987": (
        "Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster "
        "analysis. Journal of Computational and Applied Mathematics, 20, 53-65.",
        "Rousseeuw, 1987",
    ),
    "tibshirani_gap": (
        "Tibshirani, R., Walther, G., & Hastie, T. (2001). Estimating the number of clusters in a data set via "
        "the gap statistic. Journal of the Royal Statistical Society: Series B, 63(2), 411-423.",
        "Tibshirani et al., 2001",
    ),
    "calinski_harabasz": (
        "Calinski, T., & Harabasz, J. (1974). A dendrite method for cluster analysis. Communications in "
        "Statistics, 3(1), 1-27.",
        "Calinski & Harabasz, 1974",
    ),
    "davies_bouldin": (
        "Davies, D. L., & Bouldin, D. W. (1979). A cluster separation measure. IEEE Transactions on Pattern "
        "Analysis and Machine Intelligence, PAMI-1(2), 224-227.",
        "Davies & Bouldin, 1979",
    ),
    "hartigan_wong": (
        "Hartigan, J. A., & Wong, M. A. (1979). Algorithm AS 136: A k-means clustering algorithm. Journal of "
        "the Royal Statistical Society: Series C (Applied Statistics), 28(1), 100-108.",
        "Hartigan & Wong, 1979",
    ),
    "arthur_kmeanspp": (
        "Arthur, D., & Vassilvitskii, S. (2007). k-means++: The advantages of careful seeding. Proceedings of "
        "the 18th Annual ACM-SIAM Symposium on Discrete Algorithms, 1027-1035.",
        "Arthur & Vassilvitskii, 2007",
    ),
    "hubert_arabie": (
        "Hubert, L., & Arabie, P. (1985). Comparing partitions. Journal of Classification, 2(1), 193-218.",
        "Hubert & Arabie, 1985",
    ),
    "steinley_ari": (
        "Steinley, D. (2004). Properties of the Hubert-Arabie adjusted Rand index. Psychological Methods, "
        "9(3), 386-396.",
        "Steinley, 2004",
    ),
    "milligan_cooper_k": (
        "Milligan, G. W., & Cooper, M. C. (1985). An examination of procedures for determining the number of "
        "clusters in a data set. Psychometrika, 50(2), 159-179.",
        "Milligan & Cooper, 1985",
    ),
    "milligan_cooper_std": (
        "Milligan, G. W., & Cooper, M. C. (1988). A study of standardization of variables in cluster analysis. "
        "Journal of Classification, 5(2), 181-204.",
        "Milligan & Cooper, 1988",
    ),
    "gower1971": (
        "Gower, J. C. (1971). A general coefficient of similarity and some of its properties. Biometrics, "
        "27(4), 857-871.",
        "Gower, 1971",
    ),
    "sokal_rohlf": (
        "Sokal, R. R., & Rohlf, F. J. (1962). The comparison of dendrograms by objective methods. Taxon, "
        "11(2), 33-40.",
        "Sokal & Rohlf, 1962",
    ),
    "murtagh_legendre": (
        "Murtagh, F., & Legendre, P. (2014). Ward's hierarchical agglomerative clustering method: Which "
        "algorithms implement Ward's criterion? Journal of Classification, 31(3), 274-295.",
        "Murtagh & Legendre, 2014",
    ),
    "legendre_numerical": (
        "Legendre, P., & Legendre, L. (2012). Numerical Ecology (3rd English ed.). Elsevier.",
        "Legendre & Legendre, 2012",
    ),
    "tabachnick_fidell": (
        "Tabachnick, B. G., & Fidell, L. S. (2013). Using Multivariate Statistics (6th ed.). Pearson.",
        "Tabachnick & Fidell, 2013",
    ),
    "aldenderfer_blashfield": (
        "Aldenderfer, M. S., & Blashfield, R. K. (1984). Cluster Analysis. Sage.",
        "Aldenderfer & Blashfield, 1984",
    ),
    "ketchen_shook": (
        "Ketchen, D. J., & Shook, C. L. (1996). The application of cluster analysis in strategic management "
        "research: An analysis and critique. Strategic Management Journal, 17(6), 441-458.",
        "Ketchen & Shook, 1996",
    ),
    "everitt_cluster": (
        "Everitt, B. S., Landau, S., Leese, M., & Stahl, D. (2011). Cluster Analysis (5th ed.). Wiley.",
        "Everitt et al., 2011",
    ),
    "satopaa_kneedle": (
        'Satopaa, V., Albrecht, J., Irwin, D., & Raghavan, B. (2011). Finding a "kneedle" in a haystack: '
        "Detecting knee points in system behavior. 31st International Conference on Distributed Computing "
        "Systems Workshops, 166-171.",
        "Satopaa et al., 2011",
    ),
}
_REFS["cohen1988"] = (
    "Cohen, J. (1988). Statistical Power Analysis for the Behavioral Sciences (2nd ed.). Erlbaum.",
    "Cohen, 1988",
)
for _key, (_full, _cite) in _REFS.items():
    SOURCES.setdefault(_key, _full)
    CITE.setdefault(_key, _cite)

#: Indonesian names of the numbers shown in the checks ("Angka: ..."), added to the shared label list.
_STAT_NAMES_ID = {
    "SD ratio": "rasio SD",
    "average silhouette": "rata-rata silhouette",
    "smallest size": "ukuran terkecil",
    "lowest ARI": "ARI terendah",
    "outliers": "jumlah outlier",
    "largest |r|": "|r| terbesar",
    "rows left out": "baris yang ditinggalkan",
    "suggested k": "saran k",
    "chi-squared": "chi-square",
}


def _register_labels() -> None:
    from ._i18n import LABELS

    ids = LABELS.setdefault("id", {})
    for en, id_ in _STAT_NAMES_ID.items():
        ids.setdefault(en, id_)


_register_labels()


def _fmt(x: float | None, digits: int = 2) -> str:
    return format_number(x, digits)


def _and(items: Iterable[str], word: str = "and") -> str:
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + f" {word} " + items[-1]


_METRIC_NAMES = {
    "euclidean": "Euclidean",
    "manhattan": "Manhattan",
    "maximum": "maximum (Chebyshev)",
    "correlation": "correlation (1 - r)",
    "mahalanobis": "Mahalanobis",
    "gower": "Gower",
}


def _metric_name(metric: str) -> str:
    return _METRIC_NAMES.get(metric, metric)


def _rows(n: int) -> str:
    return f"{n} row" if n == 1 else f"{n} rows"


def _pct(part: float, whole: float) -> str:
    return f"{100 * part / whole:.0f}%" if whole else "0%"


# ---------------------------------------------------------------------------------------------------
# Preparing the data
# ---------------------------------------------------------------------------------------------------


@dataclass
class _Prepared:
    frame: pd.DataFrame  # the columns used, rows kept (original values)
    full_index: pd.Index
    kept: np.ndarray  # bool mask over the original rows
    columns: list[str]
    left_out: list[str]  # non-numeric columns not used
    x: np.ndarray | None  # numeric values (None for Gower with non-numeric columns)
    z: np.ndarray | None  # values used by the distances (standardized when asked)
    mean: pd.Series | None
    sd: pd.Series | None
    standardize: bool
    metric: str
    gower: A.GowerSpec | None
    n_missing: int
    scaling: str | None = None  # "z" (z-scores), "range" (0 to 1) or None
    center: np.ndarray | None = None  # subtracted before scaling
    scale: np.ndarray | None = None  # divided by after centring


def _as_frame(data: Any) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data
    if isinstance(data, pd.Series):
        return data.to_frame()
    if isinstance(data, dict):
        return pd.DataFrame(data)
    arr = np.asarray(data)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise TypeError(
            "data must be a pandas DataFrame or a 2-D array (rows = cases, columns = variables); "
            f"got an array with {arr.ndim} dimensions."
        )
    return pd.DataFrame(arr, columns=[f"x{i + 1}" for i in range(arr.shape[1])])


def _is_numeric(s: pd.Series) -> bool:
    return bool(pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s))


def _scaling_kind(standardize: bool | str) -> str | None:
    if standardize is True or standardize == "z":
        return "z"
    if standardize == "range":
        return "range"
    if standardize is False:
        return None
    raise ValueError(
        f"standardize must be True (z-scores), 'range' (rescale each variable to 0-1) or False; got {standardize!r}."
    )


def _prepare(data: Any, columns: Sequence[str] | None, standardize: bool | str, metric: str) -> _Prepared:
    kind = _scaling_kind(standardize)
    df = _as_frame(data)
    if not all(isinstance(c, str) for c in df.columns):
        df = df.rename(columns=str)
    if metric not in A.DIST_METRICS:
        raise ValueError(f"metric must be one of {A.DIST_METRICS}; got {metric!r}.")
    if columns is not None:
        if isinstance(columns, str):
            columns = [columns]
        cols = list(columns)
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise KeyError(
                f"Column(s) {missing} are not in the data. The data has: {', '.join(map(str, df.columns))}."
            )
        if len(set(cols)) != len(cols):
            raise ValueError(f"A column is listed twice in columns={cols}.")
        bad = [c for c in cols if not _is_numeric(df[c])]
        if bad and metric != "gower":
            raise ValueError(
                f"Column(s) {bad} are not numbers. k-means and the usual distances need numbers. For text or "
                "category columns use the Gower distance: pm.pam(df, k, metric='gower') or "
                "pm.hierarchical(df, k, metric='gower', method='average'), or leave them out of columns=."
            )
        left_out: list[str] = []
    elif metric == "gower":
        cols = list(df.columns)
        left_out = []
    else:
        cols = [c for c in df.columns if _is_numeric(df[c])]
        left_out = [str(c) for c in df.columns if c not in cols]
    if not cols:
        raise ValueError(
            "No numeric columns to cluster. Pick the columns with columns=[...], or use metric='gower' for "
            f"category columns. The data has: {', '.join(map(str, df.columns))}."
        )
    sub = df[cols]
    kept = ~sub.isna().any(axis=1).to_numpy()
    n_missing = int((~kept).sum())
    frame = sub.loc[kept]
    if len(frame) < 3:
        raise ValueError(
            f"Cluster analysis needs at least 3 complete rows; only {len(frame)} rows have no missing values "
            f"in {cols}."
        )
    numeric = all(_is_numeric(frame[c]) for c in cols)
    x = frame.to_numpy(dtype=float) if numeric else None
    z = x
    mean = sd = None
    gower = None
    center = scale = None
    if metric == "gower":
        gower = A.gower_spec(frame)
        kind = None
    if x is not None:
        if not np.isfinite(x).all():
            raise ValueError("The data contain infinite values; replace or drop them first.")
        mean = frame.mean()
        sd = frame.std(ddof=1)
        if kind is not None:
            flat = [str(c) for c in cols if not sd[c] > 0]
            if flat:
                raise ValueError(
                    f"Column(s) {flat} have the same value in every row, so they cannot be standardized and "
                    "cannot separate groups. Leave them out of columns=."
                )
            if kind == "z":
                center, scale = mean.to_numpy(), sd.to_numpy()
            else:
                center = frame.min().to_numpy(dtype=float)
                scale = frame.max().to_numpy(dtype=float) - center
            z = (x - center) / scale
    return _Prepared(
        frame=frame,
        full_index=df.index,
        kept=kept,
        columns=[str(c) for c in cols],
        left_out=left_out,
        x=x,
        z=z,
        mean=mean,
        sd=sd,
        standardize=kind is not None,
        metric=metric,
        gower=gower,
        n_missing=n_missing,
        scaling=kind,
        center=center,
        scale=scale,
    )


def _distances(prep: _Prepared) -> np.ndarray:
    n = len(prep.frame)
    if n > MAX_DISTANCE_ROWS:
        raise ValueError(
            f"{n} rows is too many for PAM, hierarchical clustering or choose_k with them: they keep the distance "
            f"between every pair of rows in memory (limit {MAX_DISTANCE_ROWS} rows). Use pm.kmeans() for large "
            "data, or cluster a random sample of rows (df.sample(5000, random_state=1))."
        )
    if prep.metric == "gower":
        assert prep.gower is not None  # noqa: S101 - set in _prepare
        return A.gower_matrix(prep.frame, prep.gower)
    assert prep.z is not None  # noqa: S101 - numeric data
    return A.distance_matrix(prep.z, prep.metric)


def _check_k(k: int, n: int) -> int:
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise TypeError(f"k must be a whole number such as 3; got {k!r}.")
    k = int(k)
    if k < 2:
        raise ValueError(f"k must be at least 2 (one cluster is just the whole sample); got {k}.")
    if k >= n:
        raise ValueError(f"k must be smaller than the number of rows ({n}); got {k}.")
    return k


def _seed(seed: int | None) -> int:
    if seed is None:
        return int(np.random.SeedSequence().entropy) % (2**31)  # type: ignore[arg-type]
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be a whole number or None; got {seed!r}.")
    return int(seed)


# ---------------------------------------------------------------------------------------------------
# The fitted result
# ---------------------------------------------------------------------------------------------------


@dataclass
class ClusterResult:
    """A fitted cluster analysis from :func:`kmeans`, :func:`hierarchical` or :func:`pam`.

    ``print(fit)`` explains it. Every number is an attribute.

    Attributes
    ----------
    method : str
        ``"kmeans"``, ``"hierarchical"`` or ``"pam"``.
    k : int
        Number of clusters.
    labels : pandas.Series
        Cluster number (1..k) of every row, on the index of the data you
        passed. Rows left out for missing values are ``<NA>``.
    sizes : pandas.Series
        Number of rows in each cluster.
    centers : DataFrame
        Mean of each variable in each cluster on the original scale (for
        PAM, the medoid rows; see ``medoids``).
    centers_std : DataFrame or None
        The same on the standardized scale (z-scores), when the variables
        were standardized.
    profiles : DataFrame
        Mean of each variable per cluster with the overall mean and the
        cluster means in standard-deviation units (``z_...`` columns).
    descriptions : list of (str, str)
        One plain sentence per cluster, in English and Bahasa Indonesia.
    silhouette : DataFrame
        Per row: ``cluster``, ``neighbor`` (the next-best cluster) and
        ``width`` (the silhouette width, -1 to 1).
    silhouette_clusters : DataFrame
        Size and average silhouette width per cluster.
    avg_silhouette : float
        Average silhouette width of all rows.
    withinss : pandas.Series
        Within-cluster sum of squares per cluster (on the scale used for
        clustering).
    tot_withinss, betweenss, totss : float
        Total within, between and total sum of squares; ``between_ratio`` is
        between / total.
    calinski_harabasz, davies_bouldin : float
        Two more quality measures (higher is better for the first, lower for
        the second).
    details : dict
        Method-specific numbers: for k-means ``n_init``, ``algorithm``,
        ``init``, ``seed``, ``iterations``, ``converged``, ``start_sse``,
        ``share_best``, ``stability_ari``; for hierarchical clustering
        ``linkage``, ``merge``, ``heights``, ``order``, ``scipy_linkage``,
        ``cophenetic_correlation``, ``agglomerative_coefficient``,
        ``inversions``; for PAM ``objective_build``, ``objective_swap``,
        ``swaps``, ``medoid_rows``.
    medoids : DataFrame or None
        For PAM, the medoid rows (real cases that represent each cluster).
    choose_k : ChooseKResult or None
        How k was chosen, when you left ``k=None``.
    """

    method: str
    k: int
    labels: pd.Series
    sizes: pd.Series
    centers: pd.DataFrame
    centers_std: pd.DataFrame | None
    profiles: pd.DataFrame
    descriptions: list[Text]
    silhouette: pd.DataFrame
    silhouette_clusters: pd.DataFrame
    avg_silhouette: float
    withinss: pd.Series | None
    tot_withinss: float | None
    betweenss: float | None
    totss: float | None
    between_ratio: float | None
    calinski_harabasz: float | None
    davies_bouldin: float | None
    columns: list[str]
    standardized: bool
    metric: str
    n: int
    n_missing: int
    left_out: list[str]
    details: dict[str, Any] = field(default_factory=dict)
    medoids: pd.DataFrame | None = None
    choose_k: ChooseKResult | None = None
    #: How the variables were rescaled: "z" (z-scores), "range" (0 to 1) or None.
    scaling: str | None = None
    _prep: _Prepared | None = field(default=None, repr=False)
    _d: np.ndarray | None = field(default=None, repr=False)
    _checks: list[Result] | None = field(default=None, repr=False)

    # -- names -----------------------------------------------------------------------------------
    @property
    def method_name(self) -> Text:
        if self.method == "kmeans":
            return ("k-means clustering", "Klaster k-means")
        if self.method == "pam":
            return ("PAM (k-medoids) clustering", "Klaster PAM (k-medoids)")
        link = self.details.get("linkage", "")
        return (f"Hierarchical clustering ({link} linkage)", f"Klaster hierarki (linkage {link})")

    # -- use -------------------------------------------------------------------------------------
    def predict(self, new_data: Any) -> pd.Series:
        """Assign new rows to the nearest cluster.

        k-means and hierarchical clustering use the nearest cluster mean
        (centroid) on the scale used for clustering; PAM uses the nearest
        medoid with the same distance. The new rows must have the same
        columns. Hierarchical clustering itself has no rule for new rows, so
        the nearest-centroid rule is an approximation.
        """
        prep = self._prep
        assert prep is not None  # noqa: S101 - always set by the fitting functions
        new = _as_frame(new_data)
        missing = [c for c in self.columns if c not in new.columns]
        if missing:
            raise KeyError(
                f"New data lack column(s) {missing}. The clustering used: {', '.join(self.columns)}. "
                f"The new data have: {', '.join(map(str, new.columns))}."
            )
        sub = new[self.columns]
        ok = ~sub.isna().any(axis=1).to_numpy()
        out = pd.Series(pd.array([pd.NA] * len(sub), dtype="Int64"), index=new.index, name="cluster")
        if not ok.any():
            return out
        rows = sub.loc[ok]
        if prep.metric == "gower":
            assert prep.gower is not None  # noqa: S101
            med = prep.frame.iloc[self.details["medoid_rows"]] if self.method == "pam" else None
            if med is None:
                raise ValueError(
                    "predict() with the Gower distance works for PAM only: hierarchical clusters on mixed "
                    "data have no centre to compare with."
                )
            d = A.gower_matrix(med, prep.gower, other=rows)
            lab = d.argmin(1) + 1
        else:
            bad = [c for c in self.columns if not _is_numeric(rows[c])]
            if bad:
                raise ValueError(f"Column(s) {bad} of the new data are not numbers.")
            xv = rows.to_numpy(dtype=float)
            if prep.standardize:
                assert prep.center is not None and prep.scale is not None  # noqa: S101
                xv = (xv - prep.center) / prep.scale
            if self.method == "pam":
                assert prep.z is not None  # noqa: S101
                ref = prep.z[self.details["medoid_rows"]]
            else:
                ref = self.centers_std.to_numpy() if self.centers_std is not None else self.centers.to_numpy()
            assert prep.z is not None  # noqa: S101
            d = A.cross_distances(xv, ref, prep.metric, prep.z)
            lab = d.argmin(1) + 1
        out.loc[ok] = lab
        return out

    def _centre_matrix(self) -> np.ndarray:
        prep = self._prep
        assert prep is not None  # noqa: S101
        lab = self.labels[prep.kept].to_numpy(dtype=int)
        if prep.z is None:
            raise ValueError(
                "Clusters on the Gower distance have no centre to measure from; use PAM (pm.pam), whose medoids "
                "serve as centres."
            )
        return np.vstack([prep.z[lab == c].mean(0) for c in range(1, self.k + 1)])

    def center_distances(self) -> pd.DataFrame:
        """Distances between the cluster centres, on the scale used for clustering.

        k-means and hierarchical clustering: Euclidean distances between the
        cluster means (as ``dist(km$centers)`` in R). PAM: distances between
        the medoids with the distance used for clustering. Small values mean
        two clusters are close and may be hard to tell apart.
        """
        names = [f"Cluster {c}" for c in range(1, self.k + 1)]
        if self.method == "pam":
            assert self._d is not None  # noqa: S101
            rows = self.details["medoid_rows"]
            m = self._d[np.ix_(rows, rows)]
        else:
            m = A.distance_matrix(self._centre_matrix())
        return pd.DataFrame(m, index=names, columns=names)

    def distance_to_center(self) -> pd.Series:
        """Distance of each row to the centre (k-means, hierarchical) or medoid (PAM) of its own cluster.

        On the scale used for clustering, on the index of your data (rows left
        out for missing values are NaN). Large values point to rows that fit
        their cluster poorly.
        """
        prep = self._prep
        assert prep is not None  # noqa: S101
        lab = self.labels[prep.kept].to_numpy(dtype=int)
        if self.method == "pam":
            assert self._d is not None  # noqa: S101
            med = np.asarray(self.details["medoid_rows"])
            dist = self._d[np.arange(len(lab)), med[lab - 1]]
        else:
            cen = self._centre_matrix()
            assert prep.z is not None  # noqa: S101
            dist = np.sqrt(((prep.z - cen[lab - 1]) ** 2).sum(1))
        out = pd.Series(np.nan, index=prep.full_index, name="distance_to_center")
        out[prep.kept] = dist
        return out

    def cut(self, k: int) -> pd.Series:
        """Labels for another number of clusters from the same tree (hierarchical only; R's ``cutree``)."""
        if self.method != "hierarchical":
            raise ValueError(
                "cut() works for hierarchical clustering only; refit k-means or PAM with another k."
            )
        prep = self._prep
        assert prep is not None  # noqa: S101
        k = _check_k(k, self.n)
        return _labels_series(prep, A.cutree(self.details["merge"], k)).rename(f"k={k}")

    def memberships(self, ks: Iterable[int] = range(2, 7)) -> pd.DataFrame:
        """Cluster labels for several k from the same tree, one column per k (R's ``cutree(h, k = 2:6)``)."""
        return pd.concat([self.cut(int(k)) for k in ks], axis=1)

    def compare(self, data: Any, columns: Sequence[str] | None = None, alpha: float = 0.05) -> MethodReport:
        """Validate the clusters on OTHER variables, ones not used to form them.

        For each numeric variable: one-way ANOVA (F test) with eta squared,
        Welch's ANOVA (does not assume equal spreads) and the Kruskal-Wallis
        test (ranks); for each category variable: the chi-squared test of
        independence with Cramer's V. Testing the clustering variables
        themselves is refused, because the clusters were built to differ on
        them (Aldenderfer & Blashfield, 1984).

        Parameters
        ----------
        data : DataFrame
            Rows with the same index as the data you clustered (other rows are
            ignored).
        columns : list of str, optional
            Variables to compare. By default every column not used for the
            clustering.
        alpha : float, default 0.05

        Returns
        -------
        MethodReport
            ``print(...)`` explains it; ``.table("compare")`` holds the numbers.
        """
        return _compare(self, data, columns, alpha)

    def table(self, name: str) -> pd.DataFrame:
        """One table by name; see ``tables()``."""
        return self._pm_report(checks=False).table(name)

    def tables(self) -> dict[str, pd.DataFrame]:
        """Every table of the report by name."""
        return dict(self._pm_report(checks=False).tables)

    # -- reports ---------------------------------------------------------------------------------
    def checks(self) -> list[Result]:
        """The checks of this clustering (standardization, silhouette, tiny clusters, ...)."""
        if self._checks is None:
            self._checks = _checks(self)
        return list(self._checks)

    def _pm_report(self, alpha: float = 0.05, checks: bool = True) -> MethodReport:
        return _report(self, checks=checks)

    def report(self, alpha: float = 0.05, checks: bool = True) -> MethodReport:
        """The full report (a :class:`~plainmetrics.MethodReport`)."""
        return self._pm_report(alpha=alpha, checks=checks)

    def explain(self, level: str | None = None, language: str | None = None) -> str:
        """Plain-language explanation: the clusters, their profiles, and every check."""
        return self._pm_report().explain(level, language)

    def summary(self, language: str | None = None) -> str:
        """The reading with one line per check."""
        return self._pm_report().summary(language)

    def to_markdown(self, level: str | None = None, language: str | None = None) -> str:
        return self._pm_report().to_markdown(level, language)

    def _repr_html_(self) -> str:
        return self._pm_report()._repr_html_()

    def __str__(self) -> str:
        return self.explain()

    def write_up(self, language: str | None = None) -> str:
        """A methods-and-results paragraph you can adapt for a thesis."""
        return pick(_write_up(self), language)

    def plot(self, kind: str = "clusters", **kwargs: Any) -> Any:
        """Draw a standard plot.

        ``kind`` is ``"clusters"`` (scatter on the first two principal
        components), ``"silhouette"``, ``"profiles"`` (each cluster's means in
        standard deviations from the overall mean), ``"dendrogram"``
        (hierarchical only), or, when k was chosen automatically, ``"elbow"``,
        ``"gap"`` or ``"criteria"``.
        Returns the matplotlib Figure.
        """
        if kind == "clusters":
            return plot_clusters(self, **kwargs)
        if kind == "silhouette":
            return plot_silhouette(self, **kwargs)
        if kind == "dendrogram":
            return plot_dendrogram(self, **kwargs)
        if kind == "profiles":
            return plot_profiles(self, **kwargs)
        if kind in ("elbow", "gap", "criteria"):
            if self.choose_k is None:
                raise ValueError(
                    f"plot(kind={kind!r}) needs the k-choice curves; fit with k=None or run pm.choose_k() first."
                )
            return self.choose_k.plot(kind)
        raise ValueError(
            f"kind must be 'clusters', 'silhouette', 'dendrogram', 'profiles', 'elbow' or 'gap'; got {kind!r}."
        )


# ---------------------------------------------------------------------------------------------------
# Shared summaries of a partition
# ---------------------------------------------------------------------------------------------------


def _profile_tables(
    prep: _Prepared, labels: np.ndarray, k: int
) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame, list[Text]]:
    names = [f"Cluster {c}" for c in range(1, k + 1)]
    frame = prep.frame
    numeric_cols = [c for c in frame.columns if _is_numeric(frame[c])]
    lab = pd.Series(labels, index=frame.index)
    if numeric_cols:
        means = frame[numeric_cols].groupby(lab).mean()
        means.index = names
    else:
        means = pd.DataFrame(index=names)
    centers_std = None
    if prep.z is not None and prep.standardize:
        centers_std = pd.DataFrame(
            [prep.z[labels == c].mean(0) for c in range(1, k + 1)], index=names, columns=prep.columns
        )
    prof = means.T.copy()
    if numeric_cols:
        overall = frame[numeric_cols].mean()
        sds = frame[numeric_cols].std(ddof=1).replace(0, np.nan)
        prof["Overall"] = overall
        for name in names:
            prof[f"z_{name}"] = (prof[name] - overall) / sds
    cat_cols = [c for c in frame.columns if c not in numeric_cols]
    descriptions: list[Text] = []
    n = len(labels)
    for c, name in enumerate(names, start=1):
        size = int((labels == c).sum())
        high, low = [], []
        if numeric_cols:
            zc = prof[f"z_{name}"]
            for v in numeric_cols:
                zv = zc[v]
                if np.isfinite(zv) and zv >= 0.5:
                    high.append((zv, f"{v} (z = {zv:+.1f})"))
                elif np.isfinite(zv) and zv <= -0.5:
                    low.append((zv, f"{v} (z = {zv:+.1f})"))
        high.sort(key=lambda t: -t[0])
        low.sort(key=lambda t: t[0])
        cats = []
        for v in cat_cols:
            mode = frame[v][labels == c].mode()
            if len(mode):
                share = float((frame[v][labels == c] == mode.iloc[0]).mean())
                cats.append(f"{v} = {mode.iloc[0]} ({share:.0%})")
        hi_en, hi_id = _and(t[1] for t in high), _and((t[1] for t in high), "dan")
        lo_en, lo_id = _and(t[1] for t in low), _and((t[1] for t in low), "dan")
        rest = len(high) + len(low) < len(numeric_cols)
        rest_en = "; it is near average on the rest" if rest else ""
        rest_id = "; variabel lainnya mendekati rata-rata" if rest else ""
        head_en = f"Cluster {c} ({_rows(size)}, {_pct(size, n)})"
        head_id = f"Klaster {c} ({size} baris, {_pct(size, n)})"
        if high and low:
            en = f"{head_en} is high on {hi_en} and low on {lo_en}{rest_en}."
            id_ = f"{head_id} tinggi pada {hi_id} serta rendah pada {lo_id}{rest_id}."
        elif high:
            en = f"{head_en} is high on {hi_en}{rest_en}."
            id_ = f"{head_id} tinggi pada {hi_id}{rest_id}."
        elif low:
            en = f"{head_en} is low on {lo_en}{rest_en}."
            id_ = f"{head_id} rendah pada {lo_id}{rest_id}."
        elif numeric_cols:
            en = f"{head_en} is near the average on every variable (within half a standard deviation)."
            id_ = f"{head_id} mendekati rata-rata pada semua variabel (selisih kurang dari setengah simpangan baku)."
        else:
            en, id_ = f"{head_en}.", f"{head_id}."
        if cats:
            en += " Most common: " + "; ".join(cats) + "."
            id_ += " Paling sering: " + "; ".join(cats) + "."
        descriptions.append((en, id_))
    return means, centers_std, prof, descriptions


def _silhouette_tables(
    prep: _Prepared, d: np.ndarray | None, labels: np.ndarray, k: int, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame, float, bool]:
    n = len(labels)
    sampled = False
    rows = np.arange(n)
    if d is None:
        assert prep.z is not None  # noqa: S101
        if n > SILHOUETTE_MAX_ROWS:
            rows = np.sort(rng.choice(n, size=SILHOUETTE_MAX_ROWS, replace=False))
            sampled = True
        d = A.distance_matrix(prep.z[rows], prep.metric)
    width, nb = A.silhouette(d, labels[rows])
    sil = pd.DataFrame(
        {"cluster": labels[rows], "neighbor": nb, "width": width}, index=prep.frame.index[rows]
    )
    by = sil.groupby("cluster")["width"].agg(["size", "mean"]).reindex(range(1, k + 1))
    by.columns = ["size", "avg_width"]
    by.index = [f"Cluster {c}" for c in range(1, k + 1)]
    by["size"] = by["size"].fillna(0).astype(int)
    return sil, by, float(width.mean()), sampled


def _ss(prep: _Prepared, labels: np.ndarray, k: int) -> dict[str, Any]:
    if prep.z is None:
        return {
            "withinss": None,
            "tot_withinss": None,
            "betweenss": None,
            "totss": None,
            "between_ratio": None,
            "ch": None,
            "db": None,
        }
    z = prep.z
    wss, _ = A.within_ss(z, labels)
    tss = float(((z - z.mean(0)) ** 2).sum())
    tot = float(wss.sum())
    return {
        "withinss": pd.Series(wss, index=[f"Cluster {c}" for c in range(1, k + 1)], name="withinss"),
        "tot_withinss": tot,
        "betweenss": tss - tot,
        "totss": tss,
        "between_ratio": (tss - tot) / tss if tss > 0 else float("nan"),
        "ch": A.calinski_harabasz(z, labels),
        "db": A.davies_bouldin(z, labels),
    }


def _labels_series(prep: _Prepared, labels: np.ndarray) -> pd.Series:
    out = pd.Series(
        pd.array([pd.NA] * len(prep.full_index), dtype="Int64"), index=prep.full_index, name="cluster"
    )
    out[prep.kept] = labels
    return out


def _renumber(labels: np.ndarray) -> np.ndarray:
    """Clusters numbered 1..k by first appearance in the data (as R's cutree and pam)."""
    seen: dict[int, int] = {}
    out = np.zeros(len(labels), dtype=int)
    for i, v in enumerate(labels):
        out[i] = seen.setdefault(int(v), len(seen) + 1)
    return out


def _build(
    method: str,
    prep: _Prepared,
    labels: np.ndarray,
    k: int,
    d: np.ndarray | None,
    details: dict[str, Any],
    rng: np.random.Generator,
    choose: ChooseKResult | None,
) -> ClusterResult:
    means, centers_std, prof, desc = _profile_tables(prep, labels, k)
    sil, sil_by, avg, sampled = _silhouette_tables(prep, d, labels, k, rng)
    details["silhouette_sampled"] = sampled
    ss = _ss(prep, labels, k)
    sizes = pd.Series(np.bincount(labels, minlength=k + 1)[1:], index=means.index, name="size")
    medoids = None
    centers = means
    if method == "pam":
        medoids = prep.frame.iloc[details["medoid_rows"]].copy()
        medoids.index = pd.Index([f"Cluster {c}" for c in range(1, k + 1)])
        details["medoid_labels"] = list(prep.frame.index[details["medoid_rows"]])
        if prep.x is not None:
            centers = medoids.astype(float)
            if prep.standardize:
                assert prep.z is not None  # noqa: S101
                centers_std = pd.DataFrame(
                    prep.z[details["medoid_rows"]], index=centers.index, columns=prep.columns
                )
    return ClusterResult(
        method=method,
        k=k,
        labels=_labels_series(prep, labels),
        sizes=sizes,
        centers=centers,
        centers_std=centers_std,
        profiles=prof,
        descriptions=desc,
        silhouette=sil,
        silhouette_clusters=sil_by,
        avg_silhouette=avg,
        withinss=ss["withinss"],
        tot_withinss=ss["tot_withinss"],
        betweenss=ss["betweenss"],
        totss=ss["totss"],
        between_ratio=ss["between_ratio"],
        calinski_harabasz=ss["ch"],
        davies_bouldin=ss["db"],
        columns=prep.columns,
        standardized=prep.standardize,
        metric=prep.metric,
        n=len(labels),
        n_missing=prep.n_missing,
        left_out=prep.left_out,
        details=details,
        medoids=medoids,
        choose_k=choose,
        scaling=prep.scaling,
        _prep=prep,
        _d=d,
    )


# ---------------------------------------------------------------------------------------------------
# The three methods
# ---------------------------------------------------------------------------------------------------


def _check_choice(value: str, allowed: Sequence[str], name: str) -> str:
    if value not in allowed:
        raise ValueError(f"{name} must be one of {tuple(allowed)}; got {value!r}.")
    return value


def _check_int(value: int, name: str, low: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < low:
        raise ValueError(f"{name} must be a whole number of at least {low}; got {value!r}.")
    return int(value)


def kmeans(
    data: Any,
    k: int | None = None,
    *,
    columns: Sequence[str] | None = None,
    standardize: bool | str = True,
    n_init: int = 25,
    max_iter: int = 100,
    seed: int | None = None,
    algorithm: str = "hartigan-wong",
    init: str = "k-means++",
    stability_runs: int = 5,
    k_range: Iterable[int] = range(2, 11),
    gap_B: int = 100,  # noqa: N803 - B is the name used by R's clusGap and Tibshirani et al.
) -> ClusterResult:
    """k-means clustering: split rows into k groups around their means.

    Parameters
    ----------
    data : DataFrame or 2-D array
        One row per case (person, firm, region), one column per variable.
    k : int or None
        Number of clusters. ``None`` picks it with :func:`choose_k`
        (elbow, silhouette, gap, Calinski-Harabasz and Davies-Bouldin).
    columns : list of str, optional
        Variables to cluster on. By default every numeric column; text
        columns are left out and reported.
    standardize : bool or "range", default True
        ``True``: turn every variable into z-scores first (as R's ``scale()``,
        with the sample standard deviation), so a variable in large units
        does not dominate. ``"range"``: rescale each variable to 0-1
        (minus the minimum, divided by the range; Milligan & Cooper, 1988).
        ``False``: use the variables as they are.
    n_init : int, default 25
        Number of random starts; the best one (lowest within-cluster sum of
        squares) is kept, as ``kmeans(..., nstart = 25)`` in R.
    max_iter : int, default 100
        Most update rounds per start.
    seed : int, optional
        Seed for the random starts, so you get the same result again. When
        None a seed is drawn and kept in ``fit.details["seed"]``.
    algorithm : {"hartigan-wong", "lloyd"}
        ``"hartigan-wong"`` (default, like R): Lloyd's update rounds, then
        Hartigan's single-row moves until no move lowers the within-cluster
        sum of squares, which is the stopping rule of R's Hartigan-Wong
        algorithm (this is not the AS 136 code line by line). ``"lloyd"``:
        update rounds only.
    init : {"k-means++", "random"}
        How starts are drawn: k-means++ (Arthur & Vassilvitskii, 2007) or k
        random rows (as R).
    stability_runs : int, default 5
        Repeat the whole fit with this many other seeds and compare the
        groups with the adjusted Rand index; 0 skips it.
    k_range, gap_B
        Used only when ``k=None``: the values of k to try and the number of
        reference data sets for the gap statistic.

    Returns
    -------
    ClusterResult
        ``print(fit)`` explains it; ``fit.labels`` has the cluster of each row.

    Raises
    ------
    KeyError
        A column in ``columns`` is not in the data.
    ValueError
        Too few rows, k out of range, a column has no variation, or a text
        column was given.
    """
    algorithm = _check_choice(algorithm, KMEANS_ALGORITHMS, "algorithm")
    init = _check_choice(init, INITS, "init")
    n_init = _check_int(n_init, "n_init", 1)
    max_iter = _check_int(max_iter, "max_iter", 1)
    stability_runs = _check_int(stability_runs, "stability_runs", 0)
    seed_used = _seed(seed)
    prep = _prepare(data, columns, standardize, "euclidean")
    assert prep.z is not None  # noqa: S101 - euclidean data are numeric
    choose = None
    if k is None:
        choose = choose_k(
            prep.frame,
            k_range,
            method="kmeans",
            standardize=standardize,
            n_init=n_init,
            seed=seed_used,
            gap_B=gap_B,
        )
        k = choose.recommended
    n_distinct = len(np.unique(prep.z, axis=0))
    k = _check_k(k, len(prep.frame))
    if k > n_distinct:
        raise ValueError(f"k = {k} is more than the number of different rows ({n_distinct}).")
    rng = np.random.default_rng(seed_used)
    best, sse = A.kmeans_best(
        prep.z, k, rng, n_init=n_init, algorithm=algorithm, init=init, max_iter=max_iter
    )
    labels = _renumber(best.labels)
    tol = 1e-8 * max(1.0, best.sse)
    stab: list[float] = []
    for r in range(stability_runs):
        other, _ = A.kmeans_best(
            prep.z,
            k,
            np.random.default_rng(seed_used + 1 + r),
            n_init=n_init,
            algorithm=algorithm,
            init=init,
            max_iter=max_iter,
        )
        stab.append(A.adjusted_rand(best.labels, other.labels))
    details: dict[str, Any] = {
        "n_init": n_init,
        "algorithm": algorithm,
        "init": init,
        "seed": seed_used,
        "max_iter": max_iter,
        "iterations": best.iterations,
        "converged": best.converged,
        "start_sse": sse,
        "share_best": float(np.mean(np.asarray(sse) <= best.sse + tol)),
        "stability_ari": stab,
    }
    return _build("kmeans", prep, labels, k, None, details, rng, choose)


def hierarchical(
    data: Any,
    k: int | None = None,
    *,
    columns: Sequence[str] | None = None,
    method: str = "ward.D2",
    metric: str = "euclidean",
    standardize: bool | str = True,
    k_range: Iterable[int] = range(2, 11),
    gap_B: int = 100,  # noqa: N803 - B as in clusGap
    seed: int | None = None,
) -> ClusterResult:
    """Hierarchical (agglomerative) clustering, cut into k groups.

    Every row starts as its own group; the two closest groups are joined
    step by step until one group is left. The tree of joins (dendrogram) is
    cut to give k clusters. Matches R's ``hclust(dist(x), method)`` and
    ``cutree(h, k)``.

    Parameters
    ----------
    data : DataFrame or 2-D array
    k : int or None
        Number of clusters to cut the tree into; ``None`` picks it with
        :func:`choose_k`.
    columns : list of str, optional
    method : str, default "ward.D2"
        How the distance between two groups is measured: ``"ward.D2"``
        (Ward's method: join the pair that adds least within-group
        variation), ``"ward.D"`` (R's older Ward variant), ``"complete"``
        (farthest pair), ``"average"`` (average of all pairs, UPGMA),
        ``"single"`` (closest pair), ``"mcquitty"`` (WPGMA), ``"median"``
        (WPGMC) or ``"centroid"`` (UPGMC), as in R.
    metric : str, default "euclidean"
        ``"euclidean"``, ``"manhattan"``, ``"maximum"``, ``"correlation"``
        (1 - Pearson r between rows), ``"mahalanobis"`` (takes out what
        correlated variables share) or ``"gower"`` (mixed numeric and
        category columns, as ``cluster::daisy``).
    standardize : bool or "range", default True
        z-scores first (``True``), 0-1 by the range (``"range"``) or as they
        are (``False``). Ignored for Gower, which scales by each range.
    k_range, gap_B, seed
        Used only when ``k=None``.

    Returns
    -------
    ClusterResult
        With ``details["merge"]``, ``["heights"]``, ``["order"]``,
        ``["cophenetic_correlation"]`` and ``["agglomerative_coefficient"]``.
    """
    method = _check_choice(method, A.LINKAGES, "method")
    if method in ("ward.D2", "ward.D", "centroid", "median") and metric != "euclidean":
        raise ValueError(
            f"method={method!r} is built for Euclidean distances (it works with means). Use "
            "metric='euclidean', or pick method='average' or 'complete' for other distances."
        )
    prep = _prepare(data, columns, standardize, metric)
    seed_used = _seed(seed)
    choose = None
    if k is None:
        choose = choose_k(
            prep.frame,
            k_range,
            method="hierarchical",
            linkage=method,
            metric=metric,
            standardize=standardize,
            seed=seed_used,
            gap_B=gap_B,
        )
        k = choose.recommended
    k = _check_k(k, len(prep.frame))
    d = _distances(prep)
    tree = A.hclust(d, method)
    labels = A.cutree(tree.merge, k)
    coph = A.cophenetic_matrix(tree.merge, tree.height)
    iu = np.triu_indices(len(labels), 1)
    cc = float(np.corrcoef(coph[iu], d[iu])[0, 1]) if len(labels) > 2 else float("nan")
    inversions = bool(np.any(np.diff(tree.height) < -1e-12))
    ac = None if inversions else A.agglomerative_coefficient(tree.merge, tree.height)
    details = {
        "linkage": method,
        "metric": metric,
        "merge": tree.merge,
        "heights": tree.height,
        "order": tree.order,
        "scipy_linkage": A.to_scipy_linkage(tree.merge, tree.height),
        "cophenetic_correlation": cc,
        "agglomerative_coefficient": ac,
        "inversions": inversions,
        "cut_height": _cut_height(tree.height, k),
        "seed": seed_used,
    }
    return _build("hierarchical", prep, labels, k, d, details, np.random.default_rng(seed_used), choose)


def _cut_height(height: np.ndarray, k: int) -> float:
    """A height between the (n-k)-th and the next merge: cutting the tree there gives k groups."""
    h = np.sort(height)
    n = len(h) + 1
    lo = h[n - k - 1] if n - k - 1 >= 0 else 0.0
    hi = h[n - k] if n - k < len(h) else lo
    return float((lo + hi) / 2)


def pam(
    data: Any,
    k: int | None = None,
    *,
    columns: Sequence[str] | None = None,
    metric: str = "euclidean",
    standardize: bool | str = True,
    k_range: Iterable[int] = range(2, 11),
    gap_B: int = 100,  # noqa: N803 - B as in clusGap
    seed: int | None = None,
) -> ClusterResult:
    """PAM (partitioning around medoids, also called k-medoids).

    Like k-means, but each cluster is represented by a real row, its
    medoid: the case with the smallest total distance to the others in its
    cluster. Distances are not squared, so single extreme rows pull less
    than in k-means. Matches ``cluster::pam(x, k)`` (BUILD and SWAP steps,
    Kaufman & Rousseeuw, 1990).

    Parameters
    ----------
    data : DataFrame or 2-D array
    k : int or None
        Number of clusters; ``None`` picks it with :func:`choose_k`.
    columns : list of str, optional
    metric : str, default "euclidean"
        ``"euclidean"``, ``"manhattan"``, ``"maximum"``, ``"correlation"``,
        ``"mahalanobis"`` or ``"gower"`` for mixed numeric and category
        columns.
    standardize : bool or "range", default True
        As in :func:`kmeans`.
    k_range, gap_B, seed
        Used only when ``k=None``.

    Returns
    -------
    ClusterResult
        ``fit.medoids`` holds the medoid rows; ``details["objective_build"]``
        and ``["objective_swap"]`` the average distance of rows to their
        medoid after each step.
    """
    prep = _prepare(data, columns, standardize, metric)
    seed_used = _seed(seed)
    choose = None
    if k is None:
        choose = choose_k(
            prep.frame,
            k_range,
            method="pam",
            metric=metric,
            standardize=standardize,
            seed=seed_used,
            gap_B=gap_B,
        )
        k = choose.recommended
    k = _check_k(k, len(prep.frame))
    d = _distances(prep)
    run = A.pam(d, k)
    details = {
        "metric": metric,
        "objective_build": run.objective_build,
        "objective_swap": run.objective_swap,
        "swaps": run.swaps,
        "medoid_rows": [int(m) for m in run.medoids],
        "seed": seed_used,
    }
    return _build("pam", prep, run.labels, k, d, details, np.random.default_rng(seed_used), choose)


# ---------------------------------------------------------------------------------------------------
# Choosing k
# ---------------------------------------------------------------------------------------------------


_CRITERIA: dict[str, Text] = {
    "elbow": ("elbow of the within-cluster sum of squares", "siku (elbow) jumlah kuadrat dalam klaster"),
    "silhouette": ("highest average silhouette width", "rata-rata lebar silhouette tertinggi"),
    "gap": ("gap statistic", "statistik gap"),
    "calinski_harabasz": ("highest Calinski-Harabasz index", "indeks Calinski-Harabasz tertinggi"),
    "davies_bouldin": ("lowest Davies-Bouldin index", "indeks Davies-Bouldin terendah"),
}


_SHORT_ID = {
    "elbow": "elbow",
    "silhouette": "silhouette",
    "gap": "statistik gap",
    "calinski_harabasz": "Calinski-Harabasz",
    "davies_bouldin": "Davies-Bouldin",
}
_SHORT = {
    "elbow": "elbow",
    "silhouette": "silhouette",
    "gap": "gap statistic",
    "calinski_harabasz": "Calinski-Harabasz",
    "davies_bouldin": "Davies-Bouldin",
}


@dataclass
class ChooseKResult:
    """How many clusters? The criteria from :func:`choose_k`, side by side.

    Attributes
    ----------
    table : DataFrame
        One row per k: ``wss`` (total within-cluster sum of squares; the
        elbow plot), ``avg_silhouette``, ``calinski_harabasz``,
        ``davies_bouldin``, ``logW``, ``E_logW``, ``gap`` and ``gap_se``
        (gap statistic and its simulation standard error, from k = 1).
    best : dict
        The k each criterion picks (``"elbow"``, ``"silhouette"``, ``"gap"``,
        ``"calinski_harabasz"``, ``"davies_bouldin"``).
    recommended : int
        The k most criteria agree on (ties: the one with the higher average
        silhouette).
    votes : dict
        k -> list of criteria that picked it.
    """

    table: pd.DataFrame
    best: dict[str, int]
    recommended: int
    votes: dict[int, list[str]]
    method: str
    k_range: list[int]
    gap_B: int
    gap_method: str
    space_h0: str
    d_power: float
    n: int
    columns: list[str]
    standardized: bool
    metric: str
    linkage: str | None = None
    seed: int | None = None
    scaling: str | None = None
    _checks: list[Result] | None = field(default=None, repr=False)

    @property
    def agree(self) -> bool:
        """True when at least three of the criteria (or all, if fewer) pick the recommended k."""
        n_crit = len(self.best)
        return len(self.votes.get(self.recommended, [])) >= min(3, n_crit)

    def checks(self) -> list[Result]:
        if self._checks is None:
            self._checks = [_k_check(self)]
        return list(self._checks)

    def _pm_report(self, alpha: float = 0.05, checks: bool = True) -> MethodReport:
        return _choose_report(self, checks)

    def report(self, alpha: float = 0.05, checks: bool = True) -> MethodReport:
        return self._pm_report(alpha, checks)

    def explain(self, level: str | None = None, language: str | None = None) -> str:
        return self._pm_report().explain(level, language)

    def summary(self, language: str | None = None) -> str:
        return self._pm_report().summary(language)

    def to_markdown(self, level: str | None = None, language: str | None = None) -> str:
        return self._pm_report().to_markdown(level, language)

    def _repr_html_(self) -> str:
        return self._pm_report()._repr_html_()

    def __str__(self) -> str:
        return self.explain()

    def plot(self, kind: str = "elbow", **kwargs: Any) -> Any:
        """``kind``: ``"elbow"``, ``"silhouette"``, ``"gap"`` or ``"criteria"`` (all panels)."""
        if kind == "elbow":
            return plot_elbow(self, **kwargs)
        if kind == "gap":
            return plot_gap(self, **kwargs)
        if kind in ("silhouette", "criteria"):
            return _plot_criteria(self, only=("avg_silhouette",) if kind == "silhouette" else None, **kwargs)
        raise ValueError(f"kind must be 'elbow', 'silhouette', 'gap' or 'criteria'; got {kind!r}.")


def _partition(
    z: np.ndarray | None,
    d: np.ndarray | None,
    k: int,
    method: str,
    *,
    linkage: str,
    n_init: int,
    rng: np.random.Generator,
    algorithm: str = "hartigan-wong",
    tree: A.HclustTree | None = None,
) -> np.ndarray:
    """Labels 1..k from one of the three methods."""
    if k == 1:
        n = (z if z is not None else d).shape[0]  # type: ignore[union-attr]
        return np.ones(n, dtype=int)
    if method == "kmeans":
        assert z is not None  # noqa: S101
        best, _ = A.kmeans_best(z, k, rng, n_init=n_init, algorithm=algorithm, init="k-means++", max_iter=100)
        return _renumber(best.labels)
    if method == "hierarchical":
        if tree is None:
            assert d is not None  # noqa: S101
            tree = A.hclust(d, linkage)
        return A.cutree(tree.merge, k)
    assert d is not None  # noqa: S101
    return A.pam(d, k).labels


def choose_k(
    data: Any,
    k_range: Iterable[int] = range(2, 11),
    *,
    method: str = "kmeans",
    columns: Sequence[str] | None = None,
    standardize: bool | str = True,
    linkage: str = "ward.D2",
    metric: str = "euclidean",
    n_init: int = 25,
    seed: int | None = None,
    gap_B: int = 100,  # noqa: N803 - B as in clusGap
    gap_method: str = "firstSEmax",
    space_h0: str = "scaledPCA",
    d_power: float = 1,
    gap_n_init: int = 10,
) -> ChooseKResult:
    """Compare numbers of clusters with five criteria and recommend one.

    Parameters
    ----------
    data : DataFrame or 2-D array
    k_range : iterable of int, default range(2, 11)
        The values of k to try (each at least 2 and below the number of rows).
    method : {"kmeans", "hierarchical", "pam"}
        The clustering method to run for each k.
    linkage : str, default "ward.D2"
        The hierarchical method (when ``method="hierarchical"``).
    metric : str, default "euclidean"
        Distance for hierarchical clustering and PAM. With a distance other
        than Euclidean only the silhouette is computed: the other criteria
        are built on means and squared distances.
    n_init, seed
        Starts and seed for k-means.
    gap_B : int, default 100
        Number of reference data sets for the gap statistic (``B`` in R's
        ``cluster::clusGap``); 0 skips the gap statistic.
    gap_method : str, default "firstSEmax"
        Rule that turns the gap curve into a k, as ``cluster::maxSE``:
        ``"firstSEmax"``, ``"Tibs2001SEmax"`` (Tibshirani et al., 2001),
        ``"globalSEmax"``, ``"firstmax"`` or ``"globalmax"``.
    space_h0 : {"scaledPCA", "original"}
        How reference data are drawn: uniformly in a box along the principal
        components (default, as clusGap) or along the original variables.
    d_power : float, default 1
        Power of the distances in W_k (clusGap's ``d.power``; 2 gives
        Tibshirani et al.'s squared distances).
    gap_n_init : int, default 10
        k-means starts for each reference data set (the real data use
        ``n_init``).

    Returns
    -------
    ChooseKResult
        ``print(res)`` explains it; ``res.recommended`` is the suggested k
        and ``res.table`` has every number.
    """
    method = _check_choice(method, ("kmeans", "hierarchical", "pam"), "method")
    gap_method = _check_choice(gap_method, GAP_METHODS, "gap_method")
    space_h0 = _check_choice(space_h0, SPACES, "space_h0")
    linkage = _check_choice(linkage, A.LINKAGES, "linkage")
    gap_B = _check_int(gap_B, "gap_B", 0)  # noqa: N806
    n_init = _check_int(n_init, "n_init", 1)
    gap_n_init = _check_int(gap_n_init, "gap_n_init", 1)
    if method == "kmeans" and metric != "euclidean":
        raise ValueError("k-means always uses the Euclidean distance; use method='pam' for other distances.")
    prep = _prepare(data, columns, standardize, metric)
    n = len(prep.frame)
    ks = sorted({int(k) for k in k_range})
    if not ks:
        raise ValueError("k_range is empty; give the numbers of clusters to try, for example range(2, 11).")
    for k in ks:
        _check_k(k, n)
    seed_used = _seed(seed)
    rng = np.random.default_rng(seed_used)
    euclid = metric == "euclidean" and prep.z is not None
    d = _distances(prep) if (method != "kmeans" or n <= SILHOUETTE_MAX_ROWS) else None
    tree = A.hclust(d, linkage) if method == "hierarchical" and d is not None else None
    rows = []
    kmax = max(ks)
    logw = {}
    for k in range(1, kmax + 1):
        if k > 1 and k not in ks and not (euclid and gap_B > 0):
            continue
        lab = _partition(prep.z, d, k, method, linkage=linkage, n_init=n_init, rng=rng, tree=tree)
        row: dict[str, float] = {"k": k}
        if euclid:
            assert prep.z is not None  # noqa: S101
            row["wss"] = float(A.within_ss(prep.z, lab)[0].sum())
            logw[k] = np.log(A.gap_wk(prep.z, lab, d_power))
        if k in ks:
            if d is not None:
                row["avg_silhouette"] = float(A.silhouette(d, lab)[0].mean())
            else:
                sub = np.sort(rng.choice(n, size=SILHOUETTE_MAX_ROWS, replace=False))
                assert prep.z is not None  # noqa: S101
                row["avg_silhouette"] = float(
                    A.silhouette(A.distance_matrix(prep.z[sub]), lab[sub])[0].mean()
                )
            if euclid:
                assert prep.z is not None  # noqa: S101
                row["calinski_harabasz"] = A.calinski_harabasz(prep.z, lab)
                row["davies_bouldin"] = A.davies_bouldin(prep.z, lab)
        rows.append(row)
    table = pd.DataFrame(rows).set_index("k")
    if euclid and gap_B > 0:
        assert prep.z is not None  # noqa: S101
        e_logw, se = _gap_reference(prep.z, kmax, method, linkage, gap_B, space_h0, d_power, gap_n_init, rng)
        table["logW"] = pd.Series(logw)
        table["E_logW"] = pd.Series(dict(enumerate(e_logw, start=1)))
        table["gap"] = table["E_logW"] - table["logW"]
        table["gap_se"] = pd.Series(dict(enumerate(se, start=1)))
    best: dict[str, int] = {}
    in_range = table.loc[[k for k in ks if k in table.index]]
    if "wss" in table:
        full = table.loc[[k for k in [1, *ks] if k in table.index], "wss"]
        best["elbow"] = A.knee(np.asarray(full.index, dtype=float), full.to_numpy())
        if best["elbow"] not in ks:
            best["elbow"] = ks[0]
    best["silhouette"] = int(in_range["avg_silhouette"].idxmax())
    if "gap" in table:
        g = table["gap"].to_numpy()
        best["gap"] = A.max_se(g, table["gap_se"].to_numpy(), gap_method)
    if "calinski_harabasz" in table:
        best["calinski_harabasz"] = int(in_range["calinski_harabasz"].idxmax())
        best["davies_bouldin"] = int(in_range["davies_bouldin"].idxmin())
    votes: dict[int, list[str]] = {}
    for crit, kk in best.items():
        votes.setdefault(kk, []).append(crit)
    counts = {kk: len(v) for kk, v in votes.items() if kk in ks}
    if counts:
        top = max(counts.values())
        tied = [kk for kk, c in counts.items() if c == top]
        sil = in_range["avg_silhouette"]
        recommended = int(max(tied, key=lambda kk: (sil[kk], -kk)))
    else:  # only the gap statistic voted, for k outside the range
        recommended = best["silhouette"]
    return ChooseKResult(
        table=table,
        best=best,
        recommended=recommended,
        votes=dict(sorted(votes.items())),
        method=method,
        k_range=ks,
        gap_B=gap_B if euclid else 0,
        gap_method=gap_method,
        space_h0=space_h0,
        d_power=float(d_power),
        n=n,
        columns=prep.columns,
        standardized=prep.standardize,
        metric=metric,
        linkage=linkage if method == "hierarchical" else None,
        seed=seed_used,
        scaling=prep.scaling,
    )


def _gap_reference(
    z: np.ndarray,
    kmax: int,
    method: str,
    linkage: str,
    b: int,
    space_h0: str,
    d_power: float,
    n_init: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """E[log W_k] and its simulation SE over uniform reference data (``cluster::clusGap``)."""
    n = z.shape[0]
    centre = z.mean(0)
    xs = z - centre
    v = np.linalg.svd(xs, full_matrices=False)[2].T if space_h0 == "scaledPCA" else np.eye(z.shape[1])
    xs = xs @ v
    lo, hi = xs.min(0), xs.max(0)
    logwks = np.zeros((b, kmax))
    for i in range(b):
        z1 = rng.uniform(lo, hi, size=(n, len(lo)))
        ref = z1 @ v.T + centre
        dref = A.distance_matrix(ref) if method != "kmeans" else None
        tree = A.hclust(dref, linkage) if method == "hierarchical" and dref is not None else None
        for k in range(1, kmax + 1):
            lab = _partition(ref, dref, k, method, linkage=linkage, n_init=n_init, rng=rng, tree=tree)
            logwks[i, k - 1] = np.log(A.gap_wk(ref, lab, d_power))
    e = logwks.mean(0)
    se = np.sqrt((1 + 1 / b) * logwks.var(0, ddof=1)) if b > 1 else np.zeros(kmax)
    return e, se


# ---------------------------------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------------------------------

_KEYS = (
    "cluster_scales",
    "cluster_silhouette",
    "cluster_small",
    "cluster_stability",
    "cluster_outliers",
    "cluster_correlated",
    "cluster_mixed",
    "cluster_validation",
    "cluster_inversions",
    "cluster_missing",
    "cluster_k_agreement",
)

#: Kaufman & Rousseeuw (1990) bands for the average silhouette width.
_SIL_BANDS: list[tuple[float, Text]] = [
    (0.70, ("strong structure", "struktur kuat")),
    (0.50, ("reasonable structure", "struktur yang wajar")),
    (0.25, ("weak structure that could be artificial", "struktur lemah yang mungkin hanya buatan")),
    (-1.01, ("no substantial structure", "tidak ada struktur yang berarti")),
]


def _sil_band(avg: float) -> Text:
    for cut, text in _SIL_BANDS:
        if avg > cut:
            return text
    return _SIL_BANDS[-1][1]


def _names_list(items: Sequence[Any], limit: int = 5) -> str:
    items = [str(i) for i in items]
    if len(items) > limit:
        return ", ".join(items[:limit]) + f", ... (+{len(items) - limit})"
    return ", ".join(items)


def _check_scales(fit: ClusterResult, prep: _Prepared) -> Result | None:
    if fit.metric == "gower":
        return bi_result(
            key="cluster_scales",
            outcome="gower",
            test=("Different scales (standardization)", "Skala yang berbeda (standardisasi)"),
            checks=(
                "Whether variables measured in different units count equally in the distances.",
                "Apakah variabel dengan satuan berbeda dihitung setara dalam jarak.",
            ),
            verdict=(
                "The Gower distance divides each numeric column by its range, so every column counts "
                "equally without extra standardizing.",
                "Jarak Gower membagi setiap kolom numerik dengan rentangnya (range), sehingga setiap kolom "
                "dihitung setara tanpa standardisasi tambahan.",
            ),
            meaning=("Units do not tilt the clusters.", "Satuan tidak memiringkan hasil klaster."),
            next_step=("Nothing to do.", "Tidak ada yang perlu dilakukan."),
            problem=False,
        )
    if prep.sd is None or len(prep.columns) < 2:
        return None
    sd = prep.sd
    hi, lo = str(sd.idxmax()), str(sd.idxmin())
    ratio = float(sd.max() / sd.min()) if sd.min() > 0 else float("inf")
    details = {"sd": sd.to_dict(), "ratio": ratio}
    test = ("Different scales (standardization)", "Skala yang berbeda (standardisasi)")
    checks = (
        "Whether variables measured in different units count equally in the distances. Distances add up "
        "differences, so a variable with big numbers (such as income in rupiah) would outweigh one with "
        "small numbers (such as a 1-5 rating).",
        "Apakah variabel dengan satuan berbeda dihitung setara dalam jarak. Jarak menjumlahkan selisih, "
        "sehingga variabel dengan angka besar (misalnya pendapatan dalam rupiah) akan mengalahkan variabel "
        "dengan angka kecil (misalnya skor 1-5).",
    )
    spread = (
        f"Standard deviations ranged from {_fmt(sd.min())} ({lo}) to {_fmt(sd.max())} ({hi}), a ratio of "
        f"{_fmt(ratio, 1)}.",
        f"Simpangan baku berkisar dari {_fmt(sd.min())} ({lo}) sampai {_fmt(sd.max())} ({hi}), rasio "
        f"{_fmt(ratio, 1)}.",
    )
    if fit.standardized:
        return bi_result(
            key="cluster_scales",
            outcome="standardized",
            test=test,
            checks=checks,
            verdict=(
                f"The variables were standardized (turned into z-scores: minus the mean, divided by the "
                f"standard deviation) before clustering. {spread[0]}",
                f"Variabel sudah distandardisasi (diubah menjadi z-score: dikurangi rata-rata, dibagi simpangan "
                f"baku) sebelum klaster dibentuk. {spread[1]}",
            )
            if fit.scaling != "range"
            else (
                f"The variables were rescaled to 0-1 (minus the minimum, divided by the range) before "
                f"clustering. {spread[0]}",
                f"Variabel sudah diskalakan ke 0-1 (dikurangi nilai minimum, dibagi rentang) sebelum klaster "
                f"dibentuk. {spread[1]}",
            ),
            meaning=(
                "Each variable now counts equally, whatever its units (Milligan & Cooper, 1988).",
                "Setiap variabel kini dihitung setara, apa pun satuannya (Milligan & Cooper, 1988).",
            ),
            next_step=(
                "Nothing to do. If theory says one variable should matter more, give it more weight on "
                "purpose and say so in your methods.",
                "Tidak ada yang perlu dilakukan. Jika teori menyatakan satu variabel lebih penting, beri bobot "
                "lebih secara sengaja dan jelaskan di bagian metode.",
            ),
            problem=False,
            statistic=ratio,
            statistic_name="SD ratio",
            details=details,
        )
    if ratio >= 3:
        return bi_result(
            key="cluster_scales",
            outcome="unequal",
            test=test,
            checks=checks,
            verdict=(
                f"The variables were NOT standardized and their spreads differ a lot. {spread[0]} "
                f"(Here a ratio of 3 or more counts as a big difference.)",
                f"Variabel TIDAK distandardisasi dan sebarannya sangat berbeda. {spread[1]} (Di sini rasio 3 "
                f"atau lebih dianggap perbedaan besar.)",
            ),
            meaning=(
                f"{hi} dominates the distances, so the clusters mostly follow {hi} and say little about "
                f"{lo} (Milligan & Cooper, 1988).",
                f"{hi} mendominasi jarak, sehingga klaster terutama mengikuti {hi} dan hanya sedikit "
                f"mencerminkan {lo} (Milligan & Cooper, 1988).",
            ),
            next_step=(
                "Refit with standardize=True (the default), unless the units are the same and the bigger "
                "spread is meaningful (for example all items on the same 1-5 scale).",
                "Estimasi ulang dengan standardize=True (bawaan), kecuali satuannya sama dan sebaran yang lebih "
                "besar memang bermakna (misalnya semua item pada skala 1-5 yang sama).",
            ),
            problem=True,
            statistic=ratio,
            statistic_name="SD ratio",
            details=details,
        )
    return bi_result(
        key="cluster_scales",
        outcome="similar",
        test=test,
        checks=checks,
        verdict=(
            f"The variables were not standardized, but their spreads are similar. {spread[0]}",
            f"Variabel tidak distandardisasi, tetapi sebarannya mirip. {spread[1]}",
        ),
        meaning=(
            "No single variable dominates the distances.",
            "Tidak ada satu variabel yang mendominasi jarak.",
        ),
        next_step=(
            "Fine as it is; standardizing would change little.",
            "Sudah baik; standardisasi tidak akan banyak mengubah hasil.",
        ),
        problem=False,
        statistic=ratio,
        statistic_name="SD ratio",
        details=details,
    )


def _check_silhouette(fit: ClusterResult) -> Result:
    avg = fit.avg_silhouette
    band = _sil_band(avg)
    neg = fit.silhouette.index[fit.silhouette["width"] < 0]
    n_neg = len(neg)
    neg_txt: Text = (
        (
            f" {n_neg} row(s) have a negative width, so they sit closer to another cluster than to their own: "
            f"{_names_list(neg)}.",
            f" {n_neg} baris memiliki lebar negatif, artinya lebih dekat ke klaster lain daripada ke klasternya "
            f"sendiri: {_names_list(neg)}.",
        )
        if n_neg
        else (" No row has a negative width.", " Tidak ada baris dengan lebar negatif.")
    )
    worst = fit.silhouette_clusters["avg_width"].idxmin()
    if avg > 0.50:
        problem: bool | None = False
        meaning = (
            "The clusters are well separated: rows are much closer to their own cluster than to the next one.",
            "Klaster terpisah dengan baik: baris jauh lebih dekat ke klasternya sendiri daripada ke klaster "
            "terdekat lainnya.",
        )
        nxt = (
            "Report the average silhouette width with the cluster profiles.",
            "Laporkan rata-rata lebar silhouette bersama profil klaster.",
        )
    elif avg > 0.25:
        problem = None
        meaning = (
            "The groups overlap: they are real tendencies, not sharp types. Kaufman & Rousseeuw (1990) advise "
            "checking such a result with other methods before trusting it.",
            "Kelompok saling tumpang tindih: ini kecenderungan, bukan tipe yang tegas. Kaufman & Rousseeuw "
            "(1990) menyarankan memeriksa hasil seperti ini dengan metode lain sebelum memercayainya.",
        )
        nxt = (
            f"Compare other k values (pm.choose_k) and another method (k-means, PAM, Ward); describe the clusters "
            f"as tendencies. The weakest is {worst}.",
            f"Bandingkan nilai k lain (pm.choose_k) dan metode lain (k-means, PAM, Ward); gambarkan klaster "
            f"sebagai kecenderungan. Yang paling lemah adalah {str(worst).replace('Cluster', 'Klaster')}.",
        )
    else:
        problem = True
        meaning = (
            "The rows do not form clear groups. Any split would be somewhat arbitrary.",
            "Baris-baris tidak membentuk kelompok yang jelas. Pembagian apa pun akan agak sembarang.",
        )
        nxt = (
            "Try other k values and other variables. If nothing reaches 0.26, say honestly that the data show "
            "no clear groups; that is a finding too.",
            "Coba nilai k dan variabel lain. Jika tidak ada yang mencapai 0.26, nyatakan dengan jujur bahwa "
            "data tidak menunjukkan kelompok yang jelas; itu juga sebuah temuan.",
        )
    return bi_result(
        key="cluster_silhouette",
        outcome="strong" if avg > 0.70 else "reasonable" if avg > 0.5 else "weak" if avg > 0.25 else "none",
        test=("Average silhouette width", "Rata-rata lebar silhouette"),
        checks=(
            "How well each row fits its own cluster compared with the next-closest cluster. A row's silhouette "
            "width runs from -1 (wrong cluster) through 0 (on the border) to 1 (clearly in its cluster).",
            "Seberapa cocok setiap baris dengan klasternya dibandingkan klaster terdekat berikutnya. Lebar "
            "silhouette sebuah baris berkisar dari -1 (klaster yang salah), 0 (di perbatasan), sampai 1 (jelas "
            "berada di klasternya).",
        ),
        verdict=(
            f"The average silhouette width is {_fmt(avg)}: {band[0]} by the bands of Kaufman & Rousseeuw "
            f"(1990): above 0.70 strong, 0.51-0.70 reasonable, 0.26-0.50 weak, 0.25 or less none."
            + neg_txt[0],
            f"Rata-rata lebar silhouette adalah {_fmt(avg)}: {band[1]} menurut batas Kaufman & Rousseeuw (1990): "
            f"di atas 0.70 kuat, 0.51-0.70 wajar, 0.26-0.50 lemah, 0.25 atau kurang tidak ada." + neg_txt[1],
        ),
        meaning=meaning,
        next_step=nxt,
        problem=problem,
        statistic=avg,
        statistic_name="average silhouette",
        how_to_read=(
            "Closer to 1 is better. Look also at the silhouette plot: fit.plot('silhouette').",
            "Makin dekat ke 1 makin baik. Lihat juga plot silhouette: fit.plot('silhouette').",
        ),
        details={
            "negative_rows": list(neg),
            "by_cluster": fit.silhouette_clusters["avg_width"].to_dict(),
            "k": fit.k,
            "method": fit.method,
            "linkage": fit.details.get("linkage"),
        },
    )


def _check_small(fit: ClusterResult) -> Result:
    n = fit.n
    limit = max(5.0, 0.05 * n)
    small = fit.sizes[fit.sizes < limit]
    test = ("Very small clusters", "Klaster yang sangat kecil")
    checks = (
        "Whether any cluster has fewer than 5 rows or less than 5% of the sample.",
        "Apakah ada klaster dengan kurang dari 5 baris atau kurang dari 5% sampel.",
    )
    if len(small):
        lst = ", ".join(f"{c} ({_rows(int(s))})" for c, s in small.items())
        lst_id = ", ".join(f"{c.replace('Cluster', 'Klaster')} ({int(s)} baris)" for c, s in small.items())
        return bi_result(
            key="cluster_small",
            outcome="small",
            test=test,
            checks=checks,
            verdict=(f"Small cluster(s): {lst}.", f"Klaster kecil: {lst_id}."),
            meaning=(
                "A tiny cluster is often a few unusual rows (outliers) rather than a real segment, and its "
                "profile rests on too few cases to describe a group.",
                "Klaster yang sangat kecil sering hanya beberapa baris yang tidak biasa (outlier), bukan segmen "
                "yang nyata, dan profilnya bertumpu pada terlalu sedikit kasus.",
            ),
            next_step=(
                "Look at those rows (fit.labels). Check them for data errors; try fewer clusters, or PAM "
                "(pm.pam), which is less pulled by extreme rows. Keep a small cluster only if you can explain "
                "it.",
                "Periksa baris-baris itu (fit.labels). Cek kemungkinan salah input; coba jumlah klaster yang "
                "lebih sedikit, atau PAM (pm.pam) yang kurang terpengaruh baris ekstrem. Pertahankan klaster "
                "kecil hanya bila Anda bisa menjelaskannya.",
            ),
            problem=True,
            statistic=float(small.min()),
            statistic_name="smallest size",
            details={"small": small.to_dict(), "limit": limit},
        )
    return bi_result(
        key="cluster_small",
        outcome="ok",
        test=test,
        checks=checks,
        verdict=(
            f"Every cluster has at least {int(fit.sizes.min())} rows ({_pct(fit.sizes.min(), n)} of the sample).",
            f"Setiap klaster memiliki paling sedikit {int(fit.sizes.min())} baris ({_pct(fit.sizes.min(), n)} "
            f"dari sampel).",
        ),
        meaning=(
            "Each cluster is big enough to describe as a group.",
            "Setiap klaster cukup besar untuk digambarkan sebagai kelompok.",
        ),
        next_step=("Nothing to do.", "Tidak ada yang perlu dilakukan."),
        problem=False,
        statistic=float(fit.sizes.min()),
        statistic_name="smallest size",
    )


def _check_stability(fit: ClusterResult) -> Result | None:
    aris = fit.details.get("stability_ari") or []
    if not aris:
        return None
    low = float(min(aris))
    share = fit.details["share_best"]
    test = ("Stability across random starts", "Kestabilan antar titik awal acak")
    checks = (
        "Whether k-means gives the same groups when it is run again with other random seeds. Agreement is "
        "measured by the adjusted Rand index (ARI): 1 means the same groups, about 0 means no more alike than "
        "chance (Hubert & Arabie, 1985).",
        "Apakah k-means memberi kelompok yang sama bila dijalankan ulang dengan seed acak lain. Kesamaannya "
        "diukur dengan adjusted Rand index (ARI): 1 berarti kelompok sama, sekitar 0 berarti tidak lebih mirip "
        "dari kebetulan (Hubert & Arabie, 1985).",
    )
    base = (
        f"Over {len(aris)} re-run{'s' if len(aris) != 1 else ''} (each with {fit.details['n_init']} starts) the "
        f"lowest ARI with this "
        f"solution was {_fmt(low)}. Of the {fit.details['n_init']} starts, {share:.0%} reached the best "
        f"solution.",
        f"Dari {len(aris)} kali pengulangan (masing-masing {fit.details['n_init']} titik awal), ARI terendah "
        f"dengan solusi ini adalah {_fmt(low)}. Dari {fit.details['n_init']} titik awal, {share:.0%} mencapai "
        f"solusi terbaik.",
    )
    bands = (
        "Steinley (2004) reads an ARI of 0.90 or more as excellent, 0.80 good, 0.65 moderate and below 0.65 "
        "poor.",
        "Steinley (2004) membaca ARI 0.90 atau lebih sebagai sangat baik, 0.80 baik, 0.65 sedang, dan di bawah "
        "0.65 buruk.",
    )
    if low >= 0.90:
        problem: bool | None = False
        meaning = (
            "The groups do not depend on luck in the starting points.",
            "Kelompok tidak bergantung pada keberuntungan titik awal.",
        )
        nxt = (
            "Nothing to do; report the seed you used.",
            "Tidak ada yang perlu dilakukan; laporkan seed yang dipakai.",
        )
    elif low >= 0.65:
        problem = None
        meaning = (
            "Some rows switch clusters between runs, so the borders between clusters are soft.",
            "Sebagian baris berpindah klaster antar pengulangan, sehingga batas antarklaster tidak tegas.",
        )
        nxt = (
            "Raise n_init (for example 100) and compare with PAM or Ward's method; report only clusters that "
            "come back.",
            "Naikkan n_init (misalnya 100) dan bandingkan dengan PAM atau metode Ward; laporkan hanya klaster "
            "yang muncul kembali.",
        )
    else:
        problem = True
        meaning = (
            "Different runs give clearly different groups, so this solution should not be trusted as it is.",
            "Pengulangan yang berbeda memberi kelompok yang jelas berbeda, sehingga solusi ini belum bisa "
            "dipercaya apa adanya.",
        )
        nxt = (
            "Raise n_init (for example 100), try another k, or use PAM or hierarchical clustering, which do "
            "not depend on random starts.",
            "Naikkan n_init (misalnya 100), coba k lain, atau gunakan PAM atau klaster hierarki yang tidak "
            "bergantung pada titik awal acak.",
        )
    return bi_result(
        key="cluster_stability",
        outcome="stable" if low >= 0.9 else "moderate" if low >= 0.65 else "unstable",
        test=test,
        checks=checks,
        verdict=(base[0] + " " + bands[0], base[1] + " " + bands[1]),
        meaning=meaning,
        next_step=nxt,
        problem=problem,
        statistic=low,
        statistic_name="lowest ARI",
        details={"ari": list(aris), "share_best": share},
    )


def _check_outliers(fit: ClusterResult, prep: _Prepared) -> Result | None:
    if prep.z is None or len(prep.columns) < 1 or fit.metric == "gower":
        return None
    from scipy import stats

    z = prep.z
    p = z.shape[1]
    centred = z - z.mean(0)
    cov = np.atleast_2d(np.cov(z, rowvar=False))
    inv = np.linalg.pinv(cov)
    d2 = np.einsum("ij,jk,ik->i", centred, inv, centred)
    cut = float(stats.chi2.ppf(0.999, p))
    out_idx = prep.frame.index[d2 > cut]
    details: dict[str, Any] = {"mahalanobis_sq": d2.tolist(), "cutoff": cut, "outliers": list(out_idx)}
    test = ("Outliers (unusual rows)", "Outlier (baris yang tidak biasa)")
    checks = (
        "Whether some rows are far from all the others on the variables taken together (Mahalanobis distance "
        "beyond the chi-squared cut-off at p < .001; Tabachnick & Fidell, 2013). Such rows pull k-means "
        "centres towards them.",
        "Apakah ada baris yang jauh dari semua baris lain bila semua variabel dilihat bersama (jarak "
        "Mahalanobis melewati batas chi-square pada p < .001; Tabachnick & Fidell, 2013). Baris seperti itu "
        "menarik pusat k-means ke arahnya.",
    )
    if fit.method == "kmeans" and len(out_idx) and fit.n <= PAM_COMPARE_MAX_ROWS:
        d = A.distance_matrix(z)
        alt = A.pam(d, fit.k).labels
        own = fit.labels[prep.kept].to_numpy(dtype=int)
        details["ari_kmeans_pam"] = A.adjusted_rand(own, alt)
    if not len(out_idx):
        return bi_result(
            key="cluster_outliers",
            outcome="none",
            test=test,
            checks=checks,
            verdict=(
                "No row is a multivariate outlier.",
                "Tidak ada baris yang menjadi outlier multivariat.",
            ),
            meaning=(
                "No single row is likely to pull the cluster centres.",
                "Tidak ada baris yang kemungkinan menarik pusat klaster.",
            ),
            next_step=("Nothing to do.", "Tidak ada yang perlu dilakukan."),
            problem=False,
            statistic=0.0,
            statistic_name="outliers",
            details=details,
        )
    names = _names_list(out_idx)
    verdict = (
        f"{len(out_idx)} row(s) are multivariate outliers: {names}.",
        f"{len(out_idx)} baris merupakan outlier multivariat: {names}.",
    )
    if "ari_kmeans_pam" in details:
        ari = details["ari_kmeans_pam"]
        verdict = (
            verdict[0] + f" PAM with the same k agrees with k-means at ARI = {_fmt(ari)}.",
            verdict[1] + f" PAM dengan k yang sama sejalan dengan k-means pada ARI = {_fmt(ari)}.",
        )
    if fit.method == "pam":
        return bi_result(
            key="cluster_outliers",
            outcome="robust",
            test=test,
            checks=checks,
            verdict=verdict,
            meaning=(
                "PAM uses real rows (medoids) as centres and unsquared distances, so these rows pull much less "
                "than in k-means (Kaufman & Rousseeuw, 1990).",
                "PAM memakai baris nyata (medoid) sebagai pusat dan jarak yang tidak dikuadratkan, sehingga "
                "baris-baris ini jauh kurang berpengaruh dibanding pada k-means (Kaufman & Rousseeuw, 1990).",
            ),
            next_step=(
                "Check these rows for data errors; otherwise PAM already handles them.",
                "Periksa baris-baris ini untuk kemungkinan salah input; selebihnya PAM sudah menanganinya.",
            ),
            problem=False,
            statistic=float(len(out_idx)),
            statistic_name="outliers",
            details=details,
        )
    return bi_result(
        key="cluster_outliers",
        outcome="outliers",
        test=test,
        checks=checks,
        verdict=verdict,
        meaning=(
            "k-means and Ward's method work with means and squared distances, so a few extreme rows can move a "
            "centre or end up as their own tiny cluster.",
            "k-means dan metode Ward bekerja dengan rata-rata dan jarak kuadrat, sehingga beberapa baris "
            "ekstrem bisa menggeser pusat atau membentuk klaster kecil sendiri.",
        ),
        next_step=(
            "First check these rows for data errors. Then compare with PAM (pm.pam(df, k)), which is less "
            "sensitive to outliers; if the groups stay the same (high ARI), keep your result.",
            "Pertama periksa baris-baris ini untuk kemungkinan salah input. Lalu bandingkan dengan PAM "
            "(pm.pam(df, k)) yang kurang peka terhadap outlier; bila kelompoknya tetap sama (ARI tinggi), "
            "pertahankan hasil Anda.",
        ),
        problem=True,
        statistic=float(len(out_idx)),
        statistic_name="outliers",
        details=details,
    )


def _check_correlated(prep: _Prepared) -> Result | None:
    num = [c for c in prep.columns if _is_numeric(prep.frame[c])]
    if len(num) < 2:
        return None
    r = prep.frame[num].corr()
    pairs = []
    for i, a in enumerate(num):
        for b in num[i + 1 :]:
            v = float(r.loc[a, b])
            if np.isfinite(v) and abs(v) >= 0.80:
                pairs.append((a, b, v))
    test = ("Strongly correlated variables", "Variabel yang berkorelasi kuat")
    checks = (
        "Whether two clustering variables measure nearly the same thing (|r| of 0.80 or more). Each variable "
        "adds to the distance, so two near-copies count that idea twice (Hair et al., 2019).",
        "Apakah dua variabel pembentuk klaster mengukur hal yang hampir sama (|r| 0.80 atau lebih). Setiap "
        "variabel menambah jarak, sehingga dua variabel yang hampir kembar menghitung gagasan yang sama dua "
        "kali (Hair et al., 2019).",
    )
    if not pairs:
        top = r.where(~np.eye(len(num), dtype=bool)).abs().max().max()
        return bi_result(
            key="cluster_correlated",
            outcome="ok",
            test=test,
            checks=checks,
            verdict=(
                f"No pair of variables is that strongly correlated (largest |r| = {_fmt(top)}).",
                f"Tidak ada pasangan variabel yang berkorelasi sekuat itu (|r| terbesar = {_fmt(top)}).",
            ),
            meaning=("No idea is counted twice.", "Tidak ada gagasan yang dihitung dua kali."),
            next_step=("Nothing to do.", "Tidak ada yang perlu dilakukan."),
            problem=False,
            statistic=float(top),
            statistic_name="largest |r|",
        )
    lst = "; ".join(f"{a} and {b} (r = {v:.2f})" for a, b, v in pairs)
    lst_id = "; ".join(f"{a} dan {b} (r = {v:.2f})" for a, b, v in pairs)
    return bi_result(
        key="cluster_correlated",
        outcome="correlated",
        test=test,
        checks=checks,
        verdict=(f"Strongly correlated: {lst}.", f"Berkorelasi kuat: {lst_id}."),
        meaning=(
            "What these variables share gets extra weight, so the clusters lean towards it.",
            "Hal yang sama-sama diukur variabel tersebut mendapat bobot ekstra, sehingga klaster condong ke "
            "arah itu.",
        ),
        next_step=(
            "Keep one of each pair, average them into one score, or cluster on principal component scores. The "
            "Mahalanobis distance (pm.pam(df, k, metric='mahalanobis')) also takes the overlap out. Keep both "
            "only if the extra weight is intended.",
            "Pertahankan satu dari setiap pasangan, rata-ratakan menjadi satu skor, atau bentuk klaster dari "
            "skor komponen utama (PCA). Jarak Mahalanobis (pm.pam(df, k, metric='mahalanobis')) juga "
            "menghilangkan tumpang tindih itu. Pertahankan keduanya hanya bila bobot ekstra itu memang "
            "disengaja.",
        ),
        problem=True,
        statistic=float(max(abs(v) for _, _, v in pairs)),
        statistic_name="largest |r|",
        details={"pairs": pairs},
    )


def _check_mixed(fit: ClusterResult, prep: _Prepared) -> Result | None:
    test = ("Category (non-number) columns", "Kolom kategori (bukan angka)")
    checks = (
        "Whether text or category columns were left out or handled with a distance made for them.",
        "Apakah kolom teks atau kategori ditinggalkan atau ditangani dengan jarak yang sesuai.",
    )
    if fit.metric == "gower":
        cats = [c for c, kind in (prep.gower.kinds.items() if prep.gower else []) if kind != "interval"]
        return bi_result(
            key="cluster_mixed",
            outcome="gower",
            test=test,
            checks=checks,
            verdict=(
                "The Gower distance was used (Gower, 1971; as cluster::daisy in R): numeric columns count by "
                "their difference divided by the range, category columns count 0 when equal and 1 when "
                "different, and ordered categories count by their rank."
                + (f" Category columns: {_names_list(cats, 10)}." if cats else ""),
                "Jarak Gower digunakan (Gower, 1971; seperti cluster::daisy di R): kolom numerik dihitung dari "
                "selisihnya dibagi rentang, kolom kategori bernilai 0 bila sama dan 1 bila berbeda, dan "
                "kategori berurutan dihitung dari peringkatnya."
                + (f" Kolom kategori: {_names_list(cats, 10)}." if cats else ""),
            ),
            meaning=(
                "Every column, numeric or not, takes part in forming the clusters.",
                "Setiap kolom, numerik atau bukan, ikut membentuk klaster.",
            ),
            next_step=(
                "Nothing to do. Describe the clusters with the category shares shown in the profiles.",
                "Tidak ada yang perlu dilakukan. Gambarkan klaster dengan proporsi kategori pada profil.",
            ),
            problem=False,
        )
    if not prep.left_out:
        return None
    lst = _names_list(prep.left_out, 10)
    return bi_result(
        key="cluster_mixed",
        outcome="left_out",
        test=test,
        checks=checks,
        verdict=(
            f"These columns are not numbers and were left out: {lst}.",
            f"Kolom berikut bukan angka dan tidak diikutkan: {lst}.",
        ),
        meaning=(
            "The clusters ignore them. That is right for an ID or name column, but not for a real variable such "
            "as gender or region.",
            "Klaster mengabaikan kolom tersebut. Itu tepat untuk kolom ID atau nama, tetapi tidak untuk variabel "
            "nyata seperti jenis kelamin atau daerah.",
        ),
        next_step=(
            "If they should count, use the Gower distance: pm.pam(df, k, metric='gower') or "
            "pm.hierarchical(df, k, metric='gower', method='average'). Do not turn categories into numbers "
            "such as 1, 2, 3 and use k-means.",
            "Jika kolom itu perlu dihitung, gunakan jarak Gower: pm.pam(df, k, metric='gower') atau "
            "pm.hierarchical(df, k, metric='gower', method='average'). Jangan mengubah kategori menjadi angka "
            "seperti 1, 2, 3 lalu memakai k-means.",
        ),
        problem=True,
        details={"left_out": list(prep.left_out)},
    )


def _check_validation() -> Result:
    return bi_result(
        key="cluster_validation",
        outcome="reminder",
        test=("How to validate clusters", "Cara memvalidasi klaster"),
        checks=(
            "A reminder on how to show that the clusters are meaningful.",
            "Pengingat tentang cara menunjukkan bahwa klaster bermakna.",
        ),
        verdict=(
            "Clusters are judged by their profiles and stability, not by p-values. Do not run ANOVA or t-tests "
            "on the variables used to form the clusters: the method built the clusters to differ on exactly "
            "those variables, so the p-values come out tiny even for random data (Aldenderfer & Blashfield, "
            "1984; Hair et al., 2019).",
            "Klaster dinilai dari profil dan kestabilannya, bukan dari p-value. Jangan menjalankan ANOVA atau "
            "uji t pada variabel yang dipakai membentuk klaster: metode ini memang membentuk klaster agar "
            "berbeda pada variabel tersebut, sehingga p-value akan sangat kecil bahkan untuk data acak "
            "(Aldenderfer & Blashfield, 1984; Hair et al., 2019).",
        ),
        meaning=(
            "A significant ANOVA here proves nothing about the clusters.",
            "ANOVA yang signifikan di sini tidak membuktikan apa pun tentang klaster.",
        ),
        next_step=(
            "Validate by (1) naming each cluster from its profile, (2) checking that the clusters come back with "
            "another method, seed or half of the sample, and (3) comparing clusters on OTHER variables that were "
            "not used to form them, such as sales or satisfaction (Ketchen & Shook, 1996).",
            "Validasi dengan (1) memberi nama setiap klaster dari profilnya, (2) memeriksa bahwa klaster muncul "
            "lagi dengan metode, seed, atau separuh sampel yang lain, dan (3) membandingkan klaster pada "
            "variabel LAIN yang tidak dipakai membentuknya, misalnya penjualan atau kepuasan (Ketchen & Shook, "
            "1996).",
        ),
        problem=False,
    )


def _check_inversions(fit: ClusterResult) -> Result | None:
    link = fit.details.get("linkage")
    if link not in ("centroid", "median"):
        return None
    inv = bool(fit.details.get("inversions"))
    test = ("Reversals in the tree", "Pembalikan (reversal) pada pohon")
    checks = (
        "Whether a later join happens at a lower height than an earlier one. Centroid and median linkage can "
        "do this, which makes the dendrogram hard to read (Legendre & Legendre, 2012).",
        "Apakah penggabungan yang lebih akhir terjadi pada ketinggian yang lebih rendah dari penggabungan "
        "sebelumnya. Linkage centroid dan median bisa mengalaminya, sehingga dendrogram sulit dibaca "
        "(Legendre & Legendre, 2012).",
    )
    if inv:
        return bi_result(
            key="cluster_inversions",
            outcome="reversals",
            test=test,
            checks=checks,
            verdict=(
                f"The tree has reversals: some joins with {link} linkage happen lower than earlier ones.",
                f"Pohon memiliki pembalikan: sebagian penggabungan dengan linkage {link} terjadi lebih rendah "
                f"dari penggabungan sebelumnya.",
            ),
            meaning=(
                "Cutting the tree at a height no longer gives a clean set of groups, and the agglomerative "
                "coefficient cannot be computed.",
                "Memotong pohon pada suatu ketinggian tidak lagi memberi kelompok yang rapi, dan koefisien "
                "aglomeratif tidak bisa dihitung.",
            ),
            next_step=(
                "Use method='ward.D2' or method='average' instead. (In R, centroid and median linkage are "
                "meant for squared Euclidean distances.)",
                "Gunakan method='ward.D2' atau method='average'. (Di R, linkage centroid dan median ditujukan "
                "untuk jarak Euclidean kuadrat.)",
            ),
            problem=True,
        )
    return bi_result(
        key="cluster_inversions",
        outcome="none",
        test=test,
        checks=checks,
        verdict=("The tree has no reversals.", "Pohon tidak memiliki pembalikan."),
        meaning=("The dendrogram reads normally.", "Dendrogram dapat dibaca seperti biasa."),
        next_step=("Nothing to do.", "Tidak ada yang perlu dilakukan."),
        problem=False,
    )


def _check_missing(fit: ClusterResult) -> Result | None:
    m = fit.n_missing
    if not m:
        return None
    total = m + fit.n
    share = m / total
    problem = share > 0.05
    return bi_result(
        key="cluster_missing",
        outcome="many" if problem else "few",
        test=("Rows left out for missing values", "Baris yang ditinggalkan karena nilai hilang"),
        checks=(
            "How many rows had a missing value in a clustering variable and were left out.",
            "Berapa banyak baris yang memiliki nilai hilang pada variabel pembentuk klaster dan ditinggalkan.",
        ),
        verdict=(
            f"{m} of {total} rows ({share:.0%}) were left out; their label is <NA>.",
            f"{m} dari {total} baris ({share:.0%}) ditinggalkan; labelnya <NA>.",
        ),
        meaning=(
            "If the missing rows differ from the others, a segment may be under-represented."
            if problem
            else "A small loss that is unlikely to change the clusters.",
            "Jika baris yang hilang berbeda dari yang lain, sebuah segmen bisa kurang terwakili."
            if problem
            else "Kehilangan kecil yang kemungkinan tidak mengubah klaster.",
        ),
        next_step=(
            "Check why values are missing; consider filling them in (imputation) or report the loss."
            if problem
            else "Mention the number of rows left out in your methods.",
            "Periksa mengapa nilai hilang; pertimbangkan mengisinya (imputasi) atau laporkan kehilangan ini."
            if problem
            else "Sebutkan jumlah baris yang ditinggalkan pada bagian metode.",
        ),
        problem=problem,
        statistic=float(m),
        statistic_name="rows left out",
    )


def _checks(fit: ClusterResult) -> list[Result]:
    prep = fit._prep
    assert prep is not None  # noqa: S101
    found: list[Result | None] = [
        _check_scales(fit, prep),
        _check_silhouette(fit),
        _check_small(fit),
        _check_stability(fit) if fit.method == "kmeans" else None,
        _check_outliers(fit, prep),
        _check_correlated(prep),
        _check_mixed(fit, prep),
        _check_inversions(fit) if fit.method == "hierarchical" else None,
        _check_missing(fit),
        _k_check(fit.choose_k) if fit.choose_k is not None else None,
        _check_validation(),
    ]
    out = [r for r in found if r is not None]
    for r in out:
        # The advice needs to know which method and k the checks came from, whichever checks it gets.
        r.details.setdefault("k", fit.k)
        r.details.setdefault("method", fit.method)
    return out


def _k_reasons(res: ChooseKResult) -> list[Text]:
    out: list[Text] = []
    for crit, kk in res.best.items():
        en, id_ = _CRITERIA[crit]
        out.append((f"{en}: k = {kk}", f"{id_}: k = {kk}"))
    return out


def _k_check(res: ChooseKResult) -> Result:
    rec = res.recommended
    agree = res.votes.get(rec, [])
    others = {kk: v for kk, v in res.votes.items() if kk != rec}
    picks = "; ".join(t[0] for t in _k_reasons(res))
    picks_id = "; ".join(t[1] for t in _k_reasons(res))
    gap_one = res.best.get("gap") == 1
    test = ("Do the criteria agree on k?", "Apakah kriteria sepakat tentang k?")
    checks = (
        "Whether the ways of choosing the number of clusters point to the same k.",
        "Apakah cara-cara memilih jumlah klaster menunjuk ke k yang sama.",
    )
    verdict = (
        f"Picks: {picks}. Suggested k = {rec} ({len(agree)} of {len(res.best)} criteria).",
        f"Pilihan: {picks_id}. Saran k = {rec} ({len(agree)} dari {len(res.best)} kriteria).",
    )
    if gap_one:
        verdict = (
            verdict[0]
            + " The gap statistic says k = 1: compared with random data, there may be no clusters.",
            verdict[1]
            + " Statistik gap menunjukkan k = 1: dibandingkan data acak, mungkin tidak ada klaster.",
        )
    problem = not res.agree or gap_one
    if problem:
        meaning = (
            "The criteria disagree, which is common: each looks at a different side of a good solution "
            "(Milligan & Cooper, 1985). The data alone do not settle k.",
            "Kriteria tidak sepakat, dan ini umum terjadi: masing-masing melihat sisi yang berbeda dari solusi "
            "yang baik (Milligan & Cooper, 1985). Data saja tidak cukup untuk menentukan k.",
        )
        nxt = (
            f"Fit the candidate values ({_names_list(sorted(res.votes), 6)}) and pick the one whose clusters you "
            f"can name and use; say in your report which criteria supported it. pm.advise(...) weighs the "
            f"options.",
            f"Estimasi nilai-nilai kandidat ({_names_list(sorted(res.votes), 6)}) lalu pilih yang klasternya "
            f"bisa Anda beri nama dan gunakan; sebutkan di laporan kriteria mana yang mendukungnya. "
            f"pm.advise(...) menimbang pilihannya.",
        )
    else:
        meaning = (
            f"Several criteria point to k = {rec}, which makes it a safe default.",
            f"Beberapa kriteria menunjuk k = {rec}, sehingga nilai ini pilihan awal yang aman.",
        )
        nxt = (
            f"Use k = {rec}, and still check that the clusters make sense.",
            f"Gunakan k = {rec}, dan tetap periksa apakah klasternya masuk akal.",
        )
    return bi_result(
        key="cluster_k_agreement",
        outcome="disagree" if problem else "agree",
        test=test,
        checks=checks,
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        problem=problem,
        statistic=float(rec),
        statistic_name="suggested k",
        details={
            "best": dict(res.best),
            "votes": dict(res.votes),
            "others": others,
            "gap_one": gap_one,
            "method": res.method,
        },
    )


# ---------------------------------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------------------------------

_ABOUT: Text = (
    "Cluster analysis sorts rows into groups (clusters) whose members are alike on the variables you chose. "
    "There is no outcome variable: the groups come from the data. Each cluster is then described by its "
    "profile, the average of each variable in that cluster.",
    "Analisis klaster mengelompokkan baris ke dalam kelompok (klaster) yang anggotanya mirip pada variabel "
    "yang Anda pilih. Tidak ada variabel terikat: kelompok ditemukan dari data. Setiap klaster lalu "
    "digambarkan dengan profilnya, yaitu rata-rata setiap variabel di klaster tersebut.",
)


def _scaling_phrase(scaling: str | None) -> Text:
    if scaling == "z":
        return (
            " The variables were standardized (z-scores) first.",
            " Variabel distandardisasi (z-score) terlebih dahulu.",
        )
    if scaling == "range":
        return (
            " The variables were rescaled to 0-1 (by their range) first.",
            " Variabel diskalakan ke 0-1 (dengan rentangnya) terlebih dahulu.",
        )
    return (" The variables were used on their own scales.", " Variabel dipakai dengan skala aslinya.")


def _method_lines(fit: ClusterResult) -> list[Text | Msg]:
    d = fit.details
    lines: list[Text | Msg] = []
    if fit.method == "kmeans":
        algo = (
            "Lloyd's update rounds followed by Hartigan's single-row moves (the stopping rule of R's "
            "Hartigan-Wong algorithm)"
            if d["algorithm"] == "hartigan-wong"
            else "Lloyd's update rounds"
        )
        algo_id = (
            "putaran pembaruan Lloyd lalu perpindahan satu baris ala Hartigan (aturan berhenti algoritma "
            "Hartigan-Wong di R)"
            if d["algorithm"] == "hartigan-wong"
            else "putaran pembaruan Lloyd"
        )
        lines.append(
            (
                f"k-means places k centres and moves them until each row sits with its nearest centre, making "
                f"the total within-cluster sum of squares (the squared distance of rows to their centre) as "
                f"small as possible. Here: {algo}, {d['n_init']} random starts ({d['init']}), seed "
                f"{d['seed']}; the best start was kept.",
                f"k-means menempatkan k pusat dan menggesernya sampai setiap baris berada bersama pusat "
                f"terdekatnya, sehingga total jumlah kuadrat dalam klaster (jarak kuadrat baris ke pusatnya) "
                f"sekecil mungkin. Di sini: {algo_id}, {d['n_init']} titik awal acak ({d['init']}), seed "
                f"{d['seed']}; titik awal terbaik yang dipakai.",
            )
        )
    elif fit.method == "pam":
        lines.append(
            (
                "PAM (partitioning around medoids) picks k real rows as centres (medoids) so that the total "
                f"distance of rows to their nearest medoid is as small as possible (BUILD then SWAP steps, as "
                f"R's cluster::pam). Distance: {_metric_name(fit.metric)}.",
                "PAM (partitioning around medoids) memilih k baris nyata sebagai pusat (medoid) sehingga total "
                f"jarak baris ke medoid terdekat sekecil mungkin (langkah BUILD lalu SWAP, seperti cluster::pam "
                f"di R). Jarak: {_metric_name(fit.metric)}.",
            )
        )
    else:
        lines.append(
            (
                f"Hierarchical clustering started with every row as its own group and joined the two closest "
                f"groups step by step ({d['linkage']} linkage, {_metric_name(fit.metric)} distance), as R's hclust. The tree "
                f"was then cut into {fit.k} groups (as R's cutree).",
                f"Klaster hierarki dimulai dengan setiap baris sebagai kelompok sendiri, lalu menggabungkan dua "
                f"kelompok terdekat langkah demi langkah (linkage {d['linkage']}, jarak {_metric_name(fit.metric)}), seperti "
                f"hclust di R. Pohon lalu dipotong menjadi {fit.k} kelompok (seperti cutree di R).",
            )
        )
    std = (
        _scaling_phrase(fit.scaling)
        if fit.metric != "gower"
        else (
            " The Gower distance scales each numeric column by its range.",
            " Jarak Gower menskalakan setiap kolom numerik dengan rentangnya.",
        )
    )
    miss = (
        (
            f" {fit.n_missing} row(s) with missing values were left out.",
            f" {fit.n_missing} baris dengan nilai hilang ditinggalkan.",
        )
        if fit.n_missing
        else ("", "")
    )
    lines.append(
        (
            f"{fit.n} rows, {len(fit.columns)} variables ({_names_list(fit.columns, 8)}), k = {fit.k}."
            + std[0]
            + miss[0],
            f"{fit.n} baris, {len(fit.columns)} variabel ({_names_list(fit.columns, 8)}), k = {fit.k}."
            + std[1]
            + miss[1],
        )
    )
    return lines


def _quality_lines(fit: ClusterResult) -> list[Text | Msg]:
    band = _sil_band(fit.avg_silhouette)
    lines: list[Text | Msg] = [
        (
            f"Average silhouette width: {_fmt(fit.avg_silhouette)} ({band[0]}; Kaufman & Rousseeuw, 1990). It "
            f"compares each row's distance to its own cluster with its distance to the next cluster; 1 is best."
            + (" (Computed on a random sample of rows.)" if fit.details.get("silhouette_sampled") else ""),
            f"Rata-rata lebar silhouette: {_fmt(fit.avg_silhouette)} ({band[1]}; Kaufman & Rousseeuw, 1990). "
            f"Ukuran ini membandingkan jarak setiap baris ke klasternya dengan jarak ke klaster berikutnya; 1 "
            f"paling baik."
            + (" (Dihitung dari sampel acak baris.)" if fit.details.get("silhouette_sampled") else ""),
        )
    ]
    if fit.between_ratio is not None:
        lines.append(
            (
                f"Between-cluster share of the total sum of squares: {fit.between_ratio:.1%} (between SS "
                f"{_fmt(fit.betweenss)} / total SS {_fmt(fit.totss)}). It is the part of the variation in the "
                f"data that lies between the clusters, like R-squared; it always grows with more clusters, so "
                f"use it to compare solutions with the same k.",
                f"Porsi jumlah kuadrat antarklaster dari total: {fit.between_ratio:.1%} (between SS "
                f"{_fmt(fit.betweenss)} / total SS {_fmt(fit.totss)}). Ini bagian variasi data yang berada "
                f"di antara klaster, mirip R-squared; nilainya selalu naik bila klaster ditambah, jadi pakai "
                f"untuk membandingkan solusi dengan k yang sama.",
            )
        )
        lines.append(
            (
                f"Calinski-Harabasz index: {_fmt(fit.calinski_harabasz, 1)} (between-cluster spread per "
                f"within-cluster spread; higher is better; Calinski & Harabasz, 1974). Davies-Bouldin index: "
                f"{_fmt(fit.davies_bouldin)} (how much each cluster overlaps its most similar neighbour; lower "
                f"is better, 0 is perfect; Davies & Bouldin, 1979).",
                f"Indeks Calinski-Harabasz: {_fmt(fit.calinski_harabasz, 1)} (sebaran antarklaster dibanding "
                f"sebaran dalam klaster; makin tinggi makin baik; Calinski & Harabasz, 1974). Indeks "
                f"Davies-Bouldin: {_fmt(fit.davies_bouldin)} (seberapa besar setiap klaster tumpang tindih "
                f"dengan tetangga paling miripnya; makin rendah makin baik, 0 sempurna; Davies & Bouldin, 1979).",
            )
        )
    if fit.method == "pam" or (fit._prep is not None and fit._prep.z is not None):
        cd = fit.center_distances().to_numpy()
        iu = np.triu_indices(fit.k, 1)
        pos = int(np.argmin(cd[iu]))
        a, b = iu[0][pos] + 1, iu[1][pos] + 1
        what = ("medoids", "medoid") if fit.method == "pam" else ("centres", "pusat")
        lines.append(
            (
                f"The closest pair of clusters is {a} and {b} (distance between their {what[0]}: "
                f"{_fmt(cd[iu][pos])}); the farthest pair is {_fmt(cd[iu].max())} apart. Close clusters are the "
                f"hardest to tell apart (table 'center_distances').",
                f"Pasangan klaster terdekat adalah {a} dan {b} (jarak antar{what[1]}: {_fmt(cd[iu][pos])}); "
                f"pasangan terjauh berjarak {_fmt(cd[iu].max())}. Klaster yang berdekatan paling sulit dibedakan "
                f"(tabel 'center_distances').",
            )
        )
    return lines


def _tree_lines(fit: ClusterResult) -> list[Text | Msg]:
    d = fit.details
    lines: list[Text | Msg] = [
        (
            f"Cophenetic correlation: {_fmt(d['cophenetic_correlation'])}. It is the correlation between the "
            f"original distances and the heights at which pairs of rows are joined in the tree; closer to 1 "
            f"means the tree keeps the distances well (Sokal & Rohlf, 1962).",
            f"Korelasi kofenetik: {_fmt(d['cophenetic_correlation'])}. Ini korelasi antara jarak asli dan "
            f"ketinggian saat pasangan baris digabung dalam pohon; makin dekat ke 1 makin baik pohon menjaga "
            f"jarak aslinya (Sokal & Rohlf, 1962).",
        )
    ]
    ac = d.get("agglomerative_coefficient")
    if ac is not None:
        lines.append(
            (
                f"Agglomerative coefficient: {_fmt(ac)} (from 0 to 1; near 1 means rows join their first "
                f"partner low in the tree compared with the final join, a clear group structure; Kaufman & "
                f"Rousseeuw, 1990). It grows with the number of rows, so compare it only between trees of the "
                f"same data.",
                f"Koefisien aglomeratif: {_fmt(ac)} (dari 0 sampai 1; mendekati 1 berarti baris bergabung "
                f"dengan pasangan pertamanya jauh di bawah penggabungan terakhir, tanda struktur kelompok yang "
                f"jelas; Kaufman & Rousseeuw, 1990). Nilainya naik seiring jumlah baris, jadi bandingkan hanya "
                f"antarpohon dari data yang sama.",
            )
        )
    h = np.sort(d["heights"])[::-1]
    top = ", ".join(_fmt(v) for v in h[: min(6, len(h))])
    lines.append(
        (
            f"Heights of the last joins (largest first): {top}. A big jump between two heights suggests "
            f"cutting the tree there; cutting at height {_fmt(d['cut_height'])} gives {fit.k} clusters.",
            f"Ketinggian penggabungan terakhir (terbesar dulu): {top}. Lonjakan besar di antara dua ketinggian "
            f"menandakan tempat yang baik untuk memotong pohon; memotong pada ketinggian "
            f"{_fmt(d['cut_height'])} menghasilkan {fit.k} klaster.",
        )
    )
    return lines


def _starts_lines(fit: ClusterResult) -> list[Text | Msg]:
    d = fit.details
    lines: list[Text | Msg] = [
        (
            f"{d['share_best']:.0%} of the {d['n_init']} random starts reached the best solution (total "
            f"within SS {_fmt(fit.tot_withinss)}). A low share means the result depends on luck, so more starts "
            f"help.",
            f"{d['share_best']:.0%} dari {d['n_init']} titik awal acak mencapai solusi terbaik (total within SS "
            f"{_fmt(fit.tot_withinss)}). Porsi yang rendah berarti hasil bergantung pada keberuntungan, sehingga "
            f"titik awal tambahan membantu.",
        )
    ]
    if d["stability_ari"]:
        aris = ", ".join(_fmt(a) for a in d["stability_ari"])
        lines.append(
            (
                f"Adjusted Rand index with re-runs using other seeds: {aris} (1 = the same groups).",
                f"Adjusted Rand index dengan pengulangan memakai seed lain: {aris} (1 = kelompok yang sama).",
            )
        )
    if not d["converged"]:
        lines.append(
            (
                f"The best start stopped after max_iter = {d['max_iter']} rounds before settling; raise max_iter.",
                f"Titik awal terbaik berhenti setelah max_iter = {d['max_iter']} putaran sebelum stabil; naikkan "
                f"max_iter.",
            )
        )
    return lines


def _k_lines(res: ChooseKResult) -> list[Text | Msg]:
    rec = res.recommended
    lines: list[Text | Msg] = [
        (
            f"Each criterion's pick: {'; '.join(t[0] for t in _k_reasons(res))}.",
            f"Pilihan setiap kriteria: {'; '.join(t[1] for t in _k_reasons(res))}.",
        ),
        (
            f"Suggested k = {rec}: picked by {len(res.votes.get(rec, []))} of {len(res.best)} criteria (ties go "
            f"to the higher average silhouette).",
            f"Saran k = {rec}: dipilih oleh {len(res.votes.get(rec, []))} dari {len(res.best)} kriteria (bila "
            f"seri, dipilih yang rata-rata silhouette-nya lebih tinggi).",
        ),
        (
            "The elbow is the k after which adding a cluster lowers the within-cluster sum of squares much less "
            "(found as the point farthest below the line joining the ends of the curve; Satopaa et al., 2011). "
            "The silhouette, Calinski-Harabasz and Davies-Bouldin criteria take the best value.",
            "Siku (elbow) adalah k setelah mana penambahan klaster hanya sedikit menurunkan jumlah kuadrat dalam "
            "klaster (ditemukan sebagai titik terjauh di bawah garis yang menghubungkan kedua ujung kurva; "
            "Satopaa et al., 2011). Kriteria silhouette, Calinski-Harabasz, dan Davies-Bouldin mengambil nilai "
            "terbaiknya.",
        ),
    ]
    if res.gap_B:
        lines.append(
            (
                f"The gap statistic compares the within-cluster spread with that of {res.gap_B} random data sets "
                f"with no clusters (drawn in a box along the {'principal components' if res.space_h0 == 'scaledPCA' else 'original variables'}); "
                f"rule '{res.gap_method}' as in R's cluster::maxSE (Tibshirani et al., 2001). Because the "
                f"random data change with the seed, the gap values move a little between runs.",
                f"Statistik gap membandingkan sebaran dalam klaster dengan sebaran pada {res.gap_B} data acak "
                f"tanpa klaster (diambil dalam kotak sepanjang {'komponen utama' if res.space_h0 == 'scaledPCA' else 'variabel asli'}); "
                f"aturan '{res.gap_method}' seperti cluster::maxSE di R (Tibshirani et al., 2001). Karena data "
                f"acak berubah menurut seed, nilai gap sedikit bergeser antar-run.",
            )
        )
    return lines


_COLS_ID = {
    "size": "ukuran",
    "share": "porsi",
    "avg_width": "rata_lebar",
    "Overall": "Keseluruhan",
    "wss": "wss",
    "avg_silhouette": "rata_silhouette",
    "cluster": "klaster",
    "neighbor": "tetangga",
    "width": "lebar",
    "height": "ketinggian",
}


def _id_cols(df: pd.DataFrame) -> dict[str, str]:
    out = {}
    for c in df.columns:
        s = str(c)
        if s in _COLS_ID:
            out[s] = _COLS_ID[s]
        elif "Cluster" in s:
            out[s] = s.replace("Cluster", "Klaster")
    return out


def _report(fit: ClusterResult, checks: bool = True) -> MethodReport:
    sizes = pd.DataFrame(
        {
            "size": fit.sizes,
            "share": fit.sizes / fit.n,
            "avg_width": fit.silhouette_clusters["avg_width"],
        }
    )
    sections = [
        Section(title=("What was done", "Apa yang dilakukan"), lines=list(_method_lines(fit))),
        Section(
            title=("How big is each cluster?", "Seberapa besar setiap klaster?"),
            lines=[
                (
                    "Size, share of the rows, and average silhouette width (avg_width) of each cluster (1 to k).",
                    "Ukuran, porsi baris, dan rata-rata lebar silhouette (rata_lebar) setiap klaster (1 sampai k).",
                )
            ],
            table=sizes.set_axis([str(c) for c in range(1, fit.k + 1)]),
            table_id_columns=_id_cols(sizes),
        ),
    ]
    prof = fit.profiles
    mean_cols = [c for c in prof.columns if not str(c).startswith("z_")]
    sections.append(
        Section(
            title=("What is each cluster like? (profiles)", "Seperti apa setiap klaster? (profil)"),
            lines=[
                (
                    "'High' and 'low' mean at least half a standard deviation above or below the overall mean "
                    "(z is the cluster mean minus the overall mean, in standard deviations).",
                    "'Tinggi' dan 'rendah' berarti paling sedikit setengah simpangan baku di atas atau di bawah "
                    "rata-rata keseluruhan (z adalah rata-rata klaster dikurangi rata-rata keseluruhan, dalam "
                    "satuan simpangan baku).",
                ),
                *fit.descriptions,
            ],
            table=prof[mean_cols] if mean_cols else None,
            table_id_columns=_id_cols(prof),
        )
    )
    if fit.method == "pam" and fit.medoids is not None:
        labs = ", ".join(
            f"{c}: {lab}" for c, lab in zip(fit.medoids.index, fit.details["medoid_labels"], strict=True)
        )
        labs_id = labs.replace("Cluster", "Klaster")
        sections.append(
            Section(
                title=("Medoids (the typical row of each cluster)", "Medoid (baris khas setiap klaster)"),
                lines=[
                    (
                        f"Each cluster is represented by a real row: {labs}. Average distance of rows to their "
                        f"medoid: {_fmt(fit.details['objective_swap'], 4)} after SWAP "
                        f"({_fmt(fit.details['objective_build'], 4)} after BUILD).",
                        f"Setiap klaster diwakili satu baris nyata: {labs_id}. Rata-rata jarak baris ke medoidnya: "
                        f"{_fmt(fit.details['objective_swap'], 4)} setelah SWAP "
                        f"({_fmt(fit.details['objective_build'], 4)} setelah BUILD).",
                    )
                ],
                table=fit.medoids.T,
                table_id_columns=_id_cols(fit.medoids.T),
            )
        )
    elif fit.centers_std is not None:
        sections.append(
            Section(
                title=("Cluster centres on the standardized scale", "Pusat klaster pada skala standar"),
                lines=[
                    (
                        "Mean z-score of each variable in each cluster (0 = overall average). These are the "
                        "centres the method worked with.",
                        "Rata-rata z-score setiap variabel di setiap klaster (0 = rata-rata keseluruhan). Inilah "
                        "pusat yang dipakai metode.",
                    )
                    if fit.scaling != "range"
                    else (
                        "Mean of each variable in each cluster on the 0-1 scale (0 = the lowest value, 1 = the "
                        "highest). These are the centres the method worked with.",
                        "Rata-rata setiap variabel di setiap klaster pada skala 0-1 (0 = nilai terendah, 1 = nilai "
                        "tertinggi). Inilah pusat yang dipakai metode.",
                    )
                ],
                table=fit.centers_std.T,
                table_id_columns=_id_cols(fit.centers_std.T),
            )
        )
    sections.append(
        Section(
            title=("How well separated are the clusters?", "Seberapa jelas klaster terpisah?"),
            lines=_quality_lines(fit),
        )
    )
    if fit.method == "hierarchical":
        sections.append(
            Section(title=("The tree (dendrogram)", "Pohon (dendrogram)"), lines=_tree_lines(fit))
        )
    if fit.method == "kmeans":
        sections.append(
            Section(
                title=("Did the random starts agree?", "Apakah titik awal acak sepakat?"),
                lines=_starts_lines(fit),
            )
        )
    tables: dict[str, pd.DataFrame] = {
        "sizes": sizes,
        "profiles": prof,
        "centers": fit.centers,
        "silhouette": fit.silhouette,
        "silhouette_clusters": fit.silhouette_clusters,
    }
    if fit.centers_std is not None:
        tables["centers_std"] = fit.centers_std
    if fit.method == "pam" or fit._prep is None or fit._prep.z is not None:
        tables["center_distances"] = fit.center_distances()
    if fit.withinss is not None:
        tables["withinss"] = fit.withinss.to_frame()
    if fit.medoids is not None:
        tables["medoids"] = fit.medoids
    if fit.method == "hierarchical":
        m = fit.details["merge"]
        tables["merges"] = pd.DataFrame(
            {"left": m[:, 0], "right": m[:, 1], "height": fit.details["heights"]},
            index=pd.RangeIndex(1, len(m) + 1, name="step"),
        )
    if fit.choose_k is not None:
        sections.append(
            Section(
                title=("How k was chosen", "Bagaimana k dipilih"),
                lines=_k_lines(fit.choose_k),
                table=fit.choose_k.table,
                digits=3,
            )
        )
        tables["choose_k"] = fit.choose_k.table
    return MethodReport(
        title="Checks for the cluster analysis",
        title_id="Pemeriksaan analisis klaster",
        results=fit.checks() if checks else [],
        method=fit.method_name,
        about=_ABOUT,
        sections=sections,
        tables=tables,
        fitted=fit,
    )


def _choose_report(res: ChooseKResult, checks: bool) -> MethodReport:
    meth = {"kmeans": "k-means", "pam": "PAM", "hierarchical": f"hierarchical ({res.linkage})"}[res.method]
    meth_id = {"kmeans": "k-means", "pam": "PAM", "hierarchical": f"hierarki ({res.linkage})"}[res.method]
    lines: list[Text | Msg] = [
        (
            f"Each k from {min(res.k_range)} to {max(res.k_range)} was fitted with {meth} on {res.n} rows and "
            f"{len(res.columns)} variables.{_scaling_phrase(res.scaling)[0]}",
            f"Setiap k dari {min(res.k_range)} sampai {max(res.k_range)} diestimasi dengan {meth_id} pada {res.n} "
            f"baris dan {len(res.columns)} variabel.{_scaling_phrase(res.scaling)[1]}",
        ),
        *_k_lines(res),
    ]
    if res.metric != "euclidean":
        lines.append(
            (
                f"With the {_metric_name(res.metric)} distance only the silhouette is used; the other criteria need Euclidean "
                f"distances.",
                f"Dengan jarak {_metric_name(res.metric)} hanya silhouette yang dipakai; kriteria lain membutuhkan jarak "
                f"Euclidean.",
            )
        )
    return MethodReport(
        title="Checks for the choice of k",
        title_id="Pemeriksaan pilihan k",
        results=res.checks() if checks else [],
        method=("How many clusters? (choosing k)", "Berapa jumlah klaster? (memilih k)"),
        about=(
            "There is no single right number of clusters. Several criteria each judge a different side of a good "
            "solution: compact clusters, clear gaps between them, and more structure than random data. When "
            "most agree, that k is a safe start.",
            "Tidak ada satu jumlah klaster yang pasti benar. Beberapa kriteria menilai sisi yang berbeda dari "
            "solusi yang baik: klaster yang padat, jarak yang jelas antarklaster, dan struktur yang lebih kuat "
            "dari data acak. Bila sebagian besar sepakat, k itu titik awal yang aman.",
        ),
        sections=[
            Section(
                title=("The criteria for each k", "Kriteria untuk setiap k"),
                lines=lines,
                table=res.table,
                table_id_columns=_id_cols(res.table),
            )
        ],
        tables={"criteria": res.table},
        fitted=res,
    )


def _write_up(fit: ClusterResult) -> Text:
    d = fit.details
    std = {
        "z": (
            "After standardizing the variables to z-scores, ",
            "Setelah variabel distandardisasi menjadi z-score, ",
        ),
        "range": (
            "After rescaling the variables to 0-1 by their range, ",
            "Setelah variabel diskalakan ke 0-1 dengan rentangnya, ",
        ),
    }.get(fit.scaling or "", ("", ""))
    if fit.method == "kmeans":
        how = (
            f"k-means clustering ({d['algorithm']}, {d['n_init']} random starts, seed {d['seed']})",
            f"klaster k-means ({d['algorithm']}, {d['n_init']} titik awal acak, seed {d['seed']})",
        )
    elif fit.method == "pam":
        how = (
            f"partitioning around medoids (PAM; Kaufman & Rousseeuw, 1990) with the {_metric_name(fit.metric)} distance",
            f"partitioning around medoids (PAM; Kaufman & Rousseeuw, 1990) dengan jarak {_metric_name(fit.metric)}",
        )
    else:
        how = (
            f"agglomerative hierarchical clustering with {d['linkage']} linkage and the {_metric_name(fit.metric)} distance",
            f"klaster hierarki aglomeratif dengan linkage {d['linkage']} dan jarak {_metric_name(fit.metric)}",
        )
    kpart: Text = ("", "")
    if fit.choose_k is not None:
        crits = ", ".join(_SHORT[c] for c in fit.choose_k.votes.get(fit.k, [])) or "-"
        crits_id = ", ".join(_SHORT_ID[c] for c in fit.choose_k.votes.get(fit.k, [])) or "-"
        kpart = (
            f" The number of clusters was chosen by comparing the elbow, average silhouette, gap statistic, "
            f"Calinski-Harabasz and Davies-Bouldin criteria for k = {min(fit.choose_k.k_range)} to "
            f"{max(fit.choose_k.k_range)}; k = {fit.k} was supported by: {crits}.",
            f" Jumlah klaster dipilih dengan membandingkan kriteria elbow, rata-rata silhouette, statistik gap, "
            f"Calinski-Harabasz, dan Davies-Bouldin untuk k = {min(fit.choose_k.k_range)} sampai "
            f"{max(fit.choose_k.k_range)}; k = {fit.k} didukung oleh: {crits_id}.",
        )
    sizes = ", ".join(str(int(s)) for s in fit.sizes)
    band = _sil_band(fit.avg_silhouette)
    ratio = (
        (
            f" The clusters accounted for {fit.between_ratio:.1%} of the total sum of squares.",
            f" Klaster menjelaskan {fit.between_ratio:.1%} dari total jumlah kuadrat.",
        )
        if fit.between_ratio is not None
        else ("", "")
    )
    en = (
        f"{std[0]}{fit.n} cases were grouped on {len(fit.columns)} variables ({', '.join(fit.columns)}) using "
        f"{how[0]}.{kpart[0]} The {fit.k} clusters held {sizes} cases. The average silhouette width was "
        f"{fit.avg_silhouette:.2f}, which Kaufman and Rousseeuw (1990) read as {band[0]}.{ratio[0]} "
        + " ".join(t[0] for t in fit.descriptions)
    )
    id_ = (
        f"{std[1]}{fit.n} kasus dikelompokkan berdasarkan {len(fit.columns)} variabel ({', '.join(fit.columns)}) "
        f"menggunakan {how[1]}.{kpart[1]} Sebanyak {fit.k} klaster berisi {sizes} kasus. Rata-rata lebar "
        f"silhouette adalah {fit.avg_silhouette:.2f}, yang menurut Kaufman dan Rousseeuw (1990) menunjukkan "
        f"{band[1]}.{ratio[1]} " + " ".join(t[1] for t in fit.descriptions)
    )
    return (en.strip(), id_.strip())


# ---------------------------------------------------------------------------------------------------
# Advice: the dilemmas of cluster analysis
# ---------------------------------------------------------------------------------------------------


def _advise_cluster(results: list[Result], ctx: Any) -> Any:
    """Weigh the cluster checks and set out the main choice (which k, which method, ...)."""
    from ._advice_core import Decision
    from .advisor import _opt, _status

    by = {r.key: r for r in results}
    status = _status(results)
    if status is None:
        return None
    source = next((r for r in results if "method" in r.details), None)
    k = int(source.details.get("k", 3)) if source is not None else 3
    if source is not None and source.key == "cluster_k_agreement":
        k = int(source.statistic or k)
    method = str(source.details.get("method", "kmeans")) if source is not None else "kmeans"

    def flagged(key: str, also_unclear: bool = False) -> Result | None:
        r = by.get(key)
        if r is None:
            return None
        if r.problem is True or (also_unclear and r.problem is None):
            return r
        return None

    topics: list[tuple[str, Result]] = []
    for key, unclear in (
        ("cluster_k_agreement", False),
        ("cluster_silhouette", True),
        ("cluster_outliers", False),
        ("cluster_stability", True),
        ("cluster_scales", False),
        ("cluster_small", False),
        ("cluster_mixed", False),
        ("cluster_correlated", False),
        ("cluster_inversions", False),
        ("cluster_missing", False),
    ):
        r = flagged(key, unclear)
        if r is not None:
            topics.append((key, r))
    if not topics:
        return None
    # Clear problems come before unclear results (for example outliers before weak separation).
    topics.sort(key=lambda t: 0 if t[1].problem is True else 1)
    main, res = topics[0]
    builder = _DILEMMAS[main]
    title, situation, options, rec, why, nxt, sources = builder(res, k, method, by, _opt)
    links = [_LINK_MSGS[key] for key, _ in topics[1:] if key in _LINK_MSGS and key != main]
    if (
        main in ("cluster_outliers", "cluster_stability")
        and "cluster_stability" in dict(topics)
        and main != "cluster_stability"
    ):
        links = [m for m in links if m is not _LINK_MSGS["cluster_stability"]]
    return Decision(
        issue="cluster",
        status=status,
        results=results,
        options=options,
        recommended=rec,
        situation_msg=situation,
        why_msg=why,
        next_msg=nxt,
        sources=sources,
        links=links,
        details={"topic": main, "other_topics": [key for key, _ in topics[1:]]},
        title_msg=Msg("Cluster analysis: {t}", "Analisis klaster: {t}", t=title),
    )


def _dilemma_k(res: Result, k: int, method: str, by: dict[str, Result], _opt: Any) -> tuple[Any, ...]:
    best = res.details.get("best", {})
    votes = res.details.get("votes", {})
    rec_k = int(res.statistic or k)
    sil_k = int(best.get("silhouette", rec_k))
    others = sorted(int(x) for x in votes if int(x) != rec_k)
    alt = sil_k if sil_k != rec_k else (others[0] if others else rec_k + 1)
    fn = {"kmeans": "kmeans", "pam": "pam", "hierarchical": "hierarchical"}.get(method, "kmeans")
    if res.details.get("gap_one"):
        situation = join(
            [
                Msg(
                    "The gap statistic finds no more structure than in random data (k = 1), while other criteria "
                    "still pick a k.",
                    "Statistik gap tidak menemukan struktur yang lebih kuat dari data acak (k = 1), sementara "
                    "kriteria lain tetap memilih suatu k.",
                ),
                Msg(
                    "Criteria that always pick some k (silhouette, Calinski-Harabasz) cannot say 'no clusters'; "
                    "the gap statistic can (Tibshirani et al., 2001).",
                    "Kriteria yang selalu memilih suatu k (silhouette, Calinski-Harabasz) tidak bisa mengatakan "
                    "'tidak ada klaster'; statistik gap bisa (Tibshirani et al., 2001).",
                ),
            ]
        )
        options = [
            _opt(
                "A",
                (
                    "Report that the data show no clear groups",
                    "Laporkan bahwa data tidak menunjukkan kelompok yang jelas",
                ),
                (
                    "your aim was to find out whether segments exist.",
                    "tujuan Anda adalah mengetahui apakah segmen memang ada.",
                ),
                ("An honest finding that others can trust.", "Temuan jujur yang bisa dipercaya orang lain."),
                ("No segments to describe.", "Tidak ada segmen untuk digambarkan."),
                writeup=(
                    "The gap statistic indicated no cluster structure beyond that expected in random data.",
                    "Statistik gap menunjukkan tidak ada struktur klaster melebihi yang diharapkan pada data acak.",
                ),
            ),
            _opt(
                "B",
                (f"Use k = {rec_k} as a practical split", f"Gunakan k = {rec_k} sebagai pembagian praktis"),
                (
                    "you need groups for a practical purpose (for example to target customers), even if they "
                    "blend into each other.",
                    "Anda butuh kelompok untuk tujuan praktis (misalnya menargetkan pelanggan), walau kelompoknya "
                    "saling membaur.",
                ),
                ("Usable groups.", "Kelompok yang bisa dipakai."),
                (
                    "The groups are a convenient cut, not natural types; say so.",
                    "Kelompok itu potongan yang praktis, bukan tipe alami; nyatakan hal itu.",
                ),
                code=f"pm.{fn}(df, k={rec_k})",
                writeup=(
                    f"Although the gap statistic did not indicate distinct clusters, a {rec_k}-cluster solution "
                    f"was used as a practical segmentation.",
                    f"Meskipun statistik gap tidak menunjukkan klaster yang tegas, solusi {rec_k} klaster dipakai "
                    f"sebagai segmentasi praktis.",
                ),
            ),
            _opt(
                "C",
                ("Rethink the clustering variables", "Tinjau ulang variabel pembentuk klaster"),
                (
                    "some variables may be noise that hides the groups.",
                    "sebagian variabel mungkin hanya derau (noise) yang menutupi kelompok.",
                ),
                (
                    "Clusters built on the variables that matter.",
                    "Klaster yang dibangun dari variabel yang penting.",
                ),
                (
                    "Choose variables by theory, not by trying until something works.",
                    "Pilih variabel berdasarkan teori, bukan coba-coba sampai berhasil.",
                ),
            ),
        ]
        return (
            Msg("which k, if any?", "k berapa, kalau memang ada?"),
            situation,
            options,
            None,
            Msg(
                "Whether groups exist is a finding the data must show; whether a practical split is useful depends "
                "on your purpose.",
                "Ada atau tidaknya kelompok adalah temuan yang harus ditunjukkan data; berguna atau tidaknya "
                "pembagian praktis bergantung pada tujuan Anda.",
            ),
            Msg(
                "Look at the silhouette plot and the scatter on the principal components before you decide.",
                "Lihat plot silhouette dan sebaran pada komponen utama sebelum memutuskan.",
            ),
            ["tibshirani_gap", "milligan_cooper_k", "kaufman_rousseeuw"],
        )
    situation = join(
        [
            Msg(
                "The criteria for the number of clusters disagree: {picks}.",
                "Kriteria jumlah klaster tidak sepakat: {picks_id}.",
                picks=", ".join(f"{_SHORT[c]} k = {v}" for c, v in best.items()),
                picks_id=", ".join(f"{_SHORT_ID[c]} k = {v}" for c, v in best.items()),
            ),
            Msg(
                "That is normal: each criterion rewards a different thing, such as compact clusters or wide gaps "
                "(Milligan & Cooper, 1985).",
                "Itu wajar: setiap kriteria menghargai hal yang berbeda, seperti klaster yang padat atau celah yang "
                "lebar (Milligan & Cooper, 1985).",
            ),
        ]
    )
    options = [
        _opt(
            "A",
            (f"Take k = {rec_k}, the most-voted value", f"Ambil k = {rec_k}, nilai dengan suara terbanyak"),
            (
                "you want a choice you can defend with the most criteria.",
                "Anda ingin pilihan yang didukung kriteria terbanyak.",
            ),
            ("Easy to justify in the methods section.", "Mudah dipertanggungjawabkan di bagian metode."),
            (
                "May not be the most useful split for your purpose.",
                "Mungkin bukan pembagian yang paling berguna untuk tujuan Anda.",
            ),
            code=f"pm.{fn}(df, k={rec_k})",
            writeup=(
                f"k = {rec_k} was chosen because most criteria (elbow, silhouette, gap statistic, Calinski-Harabasz, "
                f"Davies-Bouldin) supported it.",
                f"k = {rec_k} dipilih karena sebagian besar kriteria (elbow, silhouette, statistik gap, "
                f"Calinski-Harabasz, Davies-Bouldin) mendukungnya.",
            ),
        ),
        _opt(
            "B",
            (f"Take k = {alt} and compare profiles", f"Ambil k = {alt} dan bandingkan profilnya"),
            (
                f"the k = {alt} clusters are easier to name and use (for example clear customer segments).",
                f"klaster dengan k = {alt} lebih mudah diberi nama dan dipakai (misalnya segmen pelanggan yang jelas).",
            ),
            (
                "Groups that serve your research question.",
                "Kelompok yang menjawab pertanyaan penelitian Anda.",
            ),
            (
                "You must explain why fewer criteria back it.",
                "Anda harus menjelaskan mengapa kriteria yang mendukungnya lebih sedikit.",
            ),
            code=f"pm.{fn}(df, k={alt})",
            writeup=(
                f"k = {alt} was chosen because its clusters were the most interpretable, with support from the "
                f"{', '.join(_SHORT[c] for c, v in best.items() if int(v) == alt) or 'profile'} criterion.",
                f"k = {alt} dipilih karena klasternya paling mudah ditafsirkan, didukung oleh kriteria "
                f"{', '.join(_SHORT_ID[c] for c, v in best.items() if int(v) == alt) or 'profil'}.",
            ),
        ),
        _opt(
            "C",
            ("Report both solutions", "Laporkan kedua solusi"),
            (
                "the two solutions are nested (one splits a cluster of the other) and both are meaningful.",
                "kedua solusi bertingkat (satu memecah klaster dari solusi lain) dan keduanya bermakna.",
            ),
            ("Readers see how the groups split.", "Pembaca melihat bagaimana kelompok terpecah."),
            ("A longer results section.", "Bagian hasil menjadi lebih panjang."),
        ),
    ]
    rec = "A" if len(votes.get(rec_k, votes.get(str(rec_k), []))) >= 2 else None
    return (
        Msg("which number of clusters?", "berapa jumlah klasternya?"),
        situation,
        options,
        rec,
        Msg(
            "More criteria pick k = {k} than any other value, so it is the safest default; still, the final choice "
            "should give clusters you can describe and use (Hair et al., 2019).",
            "Lebih banyak kriteria memilih k = {k} dibanding nilai lain, sehingga nilai ini pilihan awal paling aman; "
            "namun pilihan akhir harus memberi klaster yang bisa Anda jelaskan dan gunakan (Hair et al., 2019).",
            k=rec_k,
        )
        if rec
        else Msg(
            "No value has more than one criterion behind it, so let the usefulness of the profiles decide "
            "(Hair et al., 2019).",
            "Tidak ada nilai yang didukung lebih dari satu kriteria, jadi biarkan kegunaan profil yang menentukan "
            "(Hair et al., 2019).",
        ),
        Msg(
            "Fit the candidate values, compare their profiles and silhouette plots, and name the clusters.",
            "Estimasi nilai-nilai kandidat, bandingkan profil dan plot silhouette-nya, lalu beri nama klasternya.",
        ),
        ["milligan_cooper_k", "tibshirani_gap", "rousseeuw1987", "hair"],
    )


def _dilemma_weak(res: Result, k: int, method: str, by: dict[str, Result], _opt: Any) -> tuple[Any, ...]:
    avg = float(res.statistic or 0.0)
    none = res.problem is True
    situation = join(
        [
            Msg(
                "The average silhouette width is {v}, which Kaufman & Rousseeuw (1990) call {band}.",
                "Rata-rata lebar silhouette adalah {v}, yang oleh Kaufman & Rousseeuw (1990) disebut {band}.",
                v=f"{avg:.2f}",
                band=Msg(*_sil_band(avg)),
            ),
            Msg(
                "Clusters always come out of the method, even from random data, so weak separation means the "
                "groups may be a convenient cut rather than real types.",
                "Metode klaster selalu menghasilkan klaster, bahkan dari data acak, sehingga pemisahan yang lemah "
                "berarti kelompok mungkin hanya potongan praktis, bukan tipe yang nyata.",
            ),
        ]
    )
    alt = "pam" if method != "pam" else "kmeans"
    options = [
        _opt(
            "A",
            (
                "Keep the clusters and describe them as tendencies",
                "Pertahankan klaster dan gambarkan sebagai kecenderungan",
            ),
            (
                "the profiles make sense and you need groups.",
                "profilnya masuk akal dan Anda membutuhkan kelompok.",
            ),
            ("You keep a usable result.", "Anda tetap punya hasil yang bisa dipakai."),
            (
                "You must report the weak silhouette and avoid calling the clusters distinct types.",
                "Anda harus melaporkan silhouette yang lemah dan tidak menyebut klaster sebagai tipe yang tegas.",
            ),
            writeup=(
                f"The average silhouette width ({avg:.2f}) indicated overlapping clusters, so they are described "
                f"as tendencies rather than distinct types.",
                f"Rata-rata lebar silhouette ({avg:.2f}) menunjukkan klaster yang tumpang tindih, sehingga klaster "
                f"digambarkan sebagai kecenderungan, bukan tipe yang tegas.",
            ),
        ),
        _opt(
            "B",
            ("Compare another k and another method", "Bandingkan k lain dan metode lain"),
            ("you have not yet compared alternatives.", "Anda belum membandingkan alternatif."),
            (
                "You find out whether a clearer solution exists.",
                "Anda tahu apakah ada solusi yang lebih jelas.",
            ),
            ("More runs to compare and report.", "Lebih banyak hasil untuk dibandingkan dan dilaporkan."),
            code=f"pm.choose_k(df, method={method!r}); pm.{alt}(df, k={k})",
        ),
        _opt(
            "C",
            ("Rethink the variables", "Tinjau ulang variabel"),
            (
                "some variables do not separate anyone, or several measure the same thing.",
                "sebagian variabel tidak membedakan siapa pun, atau beberapa mengukur hal yang sama.",
            ),
            (
                "Clusters built on what matters for your question.",
                "Klaster dibangun dari hal yang penting bagi pertanyaan Anda.",
            ),
            (
                "Pick variables by theory, not by trial and error.",
                "Pilih variabel berdasarkan teori, bukan coba-coba.",
            ),
        ),
    ]
    return (
        Msg("the clusters are weakly separated", "klaster terpisah dengan lemah"),
        situation,
        options,
        "C" if none else "B",
        Msg(
            "With no real structure, more tuning of k or method rarely helps; the variables are the place to look "
            "(Everitt et al., 2011).",
            "Tanpa struktur yang nyata, mengutak-atik k atau metode jarang membantu; variabelnya yang perlu "
            "ditinjau (Everitt et al., 2011).",
        )
        if none
        else Msg(
            "Weak structure is common in survey data. First check whether another k or method separates the groups "
            "better; if not, option A is honest and fine (Kaufman & Rousseeuw, 1990).",
            "Struktur lemah umum pada data survei. Periksa dulu apakah k atau metode lain memisahkan kelompok "
            "lebih baik; jika tidak, pilihan A jujur dan dapat diterima (Kaufman & Rousseeuw, 1990).",
        ),
        Msg(
            "Compare the average silhouette across your candidates and look at the silhouette plot.",
            "Bandingkan rata-rata silhouette antarkandidat dan lihat plot silhouette-nya.",
        ),
        ["kaufman_rousseeuw", "rousseeuw1987", "everitt_cluster"],
    )


def _dilemma_method(res: Result, k: int, method: str, by: dict[str, Result], _opt: Any) -> tuple[Any, ...]:
    outliers = by.get("cluster_outliers")
    has_out = outliers is not None and outliers.problem is True
    stab = by.get("cluster_stability")
    unstable = stab is not None and stab.problem is not False
    parts = []
    if has_out:
        assert outliers is not None  # noqa: S101
        parts.append(
            Msg(
                "Some rows are multivariate outliers ({rows}), and k-means or Ward's method can be pulled by them.",
                "Ada baris yang merupakan outlier multivariat ({rows}), dan k-means atau metode Ward bisa "
                "tertarik olehnya.",
                rows=_names_list(outliers.details.get("outliers", [])),
            )
        )
        if "ari_kmeans_pam" in outliers.details:
            parts.append(
                Msg(
                    "PAM agrees with k-means at ARI = {a}.",
                    "PAM sejalan dengan k-means pada ARI = {a}.",
                    a=f"{outliers.details['ari_kmeans_pam']:.2f}",
                )
            )
    if unstable:
        parts.append(
            Msg(
                "Re-running k-means with other seeds changes some groups.",
                "Menjalankan ulang k-means dengan seed lain mengubah sebagian kelompok.",
            )
        )
    options = [
        _opt(
            "A",
            ("Keep k-means with more starts", "Pertahankan k-means dengan titik awal lebih banyak"),
            (
                "the groups settle with more starts, and any outliers are real and few.",
                "kelompok menjadi stabil dengan titik awal lebih banyak, dan outlier (jika ada) nyata serta sedikit.",
            ),
            (
                "Means are easy to explain; the most common method.",
                "Rata-rata mudah dijelaskan; metode yang paling umum.",
            ),
            ("Extreme rows still pull the centres.", "Baris ekstrem tetap menarik pusat klaster."),
            code=f"pm.kmeans(df, k={k}, n_init=100)",
        ),
        _opt(
            "B",
            ("Switch to PAM (k-medoids)", "Beralih ke PAM (k-medoids)"),
            (
                "there are outliers or the variables are skewed.",
                "ada outlier atau variabel menceng (skewed).",
            ),
            (
                "Each cluster is a real, typical row, and extreme rows pull much less (Kaufman & Rousseeuw, 1990).",
                "Setiap klaster diwakili baris nyata yang khas, dan baris ekstrem jauh kurang berpengaruh "
                "(Kaufman & Rousseeuw, 1990).",
            ),
            (
                "Slower on very large data (it needs all pairwise distances).",
                "Lebih lambat pada data sangat besar (butuh semua jarak antarpasangan).",
            ),
            code=f"pm.pam(df, k={k})",
            writeup=(
                "Because of outlying cases, partitioning around medoids (PAM) was used instead of k-means.",
                "Karena ada kasus pencilan, digunakan partitioning around medoids (PAM) sebagai pengganti k-means.",
            ),
        ),
        _opt(
            "C",
            (
                "Two steps: Ward's tree to see k, then k-means",
                "Dua langkah: pohon Ward untuk melihat k, lalu k-means",
            ),
            (
                "you want to see the structure first, as Hair et al. (2019) suggest.",
                "Anda ingin melihat strukturnya dulu, seperti saran Hair et al. (2019).",
            ),
            (
                "The dendrogram shows k; k-means then refines the groups.",
                "Dendrogram menunjukkan k; k-means lalu memperhalus kelompok.",
            ),
            (
                "Two analyses to report; Ward is also pulled by outliers.",
                "Dua analisis untuk dilaporkan; Ward juga tertarik oleh outlier.",
            ),
            code=f"pm.hierarchical(df, k={k}, method='ward.D2').plot('dendrogram')",
        ),
    ]
    return (
        Msg("k-means, hierarchical or PAM?", "k-means, hierarki, atau PAM?"),
        join(parts) if parts else Msg("The method choice needs a look.", "Pilihan metode perlu ditinjau."),
        options,
        "B" if has_out else "A",
        Msg(
            "PAM resists outliers because it uses medoids and unsquared distances; if it gives the same groups "
            "(high ARI), your k-means result was not driven by them.",
            "PAM tahan terhadap outlier karena memakai medoid dan jarak yang tidak dikuadratkan; bila hasilnya sama "
            "(ARI tinggi), hasil k-means Anda tidak digerakkan oleh outlier.",
        )
        if has_out
        else Msg(
            "Groups that change with the seed usually mean too few starts or soft borders between clusters. More "
            "starts fix the first; if the groups still change, the borders are soft and PAM or Ward's method may "
            "suit better.",
            "Kelompok yang berubah menurut seed biasanya berarti titik awal terlalu sedikit atau batas antarklaster "
            "yang lunak. Titik awal tambahan mengatasi yang pertama; bila kelompok masih berubah, batasnya memang "
            "lunak dan PAM atau metode Ward mungkin lebih cocok.",
        ),
        Msg(
            "Fit the alternative and compare the two labelings with the adjusted Rand index.",
            "Estimasi alternatifnya dan bandingkan kedua pelabelan dengan adjusted Rand index.",
        ),
        ["kaufman_rousseeuw", "tabachnick_fidell", "steinley_ari", "hair"],
    )


def _dilemma_scales(res: Result, k: int, method: str, by: dict[str, Result], _opt: Any) -> tuple[Any, ...]:
    fn = {"kmeans": "kmeans", "pam": "pam", "hierarchical": "hierarchical"}.get(method, "kmeans")
    ratio = float(res.statistic or 0.0)
    options = [
        _opt(
            "A",
            ("Standardize to z-scores", "Standardisasi menjadi z-score"),
            ("the variables are in different units.", "variabel memiliki satuan yang berbeda."),
            (
                "Every variable counts equally; the usual choice (R's scale()).",
                "Setiap variabel dihitung setara; pilihan yang lazim (scale() di R).",
            ),
            (
                "Variables with a naturally bigger spread lose that extra weight.",
                "Variabel yang sebarannya memang lebih besar kehilangan bobot ekstra itu.",
            ),
            code=f"pm.{fn}(df, k={k}, standardize=True)",
            writeup=(
                "Variables were standardized to z-scores before clustering because they were measured in different units.",
                "Variabel distandardisasi menjadi z-score sebelum analisis klaster karena satuannya berbeda.",
            ),
        ),
        _opt(
            "B",
            ("Keep the original scales", "Pertahankan skala asli"),
            (
                "all variables share one unit (for example items on the same 1-5 scale) and a bigger spread is "
                "meaningful.",
                "semua variabel memakai satuan yang sama (misalnya item pada skala 1-5 yang sama) dan sebaran yang "
                "lebih besar memang bermakna.",
            ),
            ("Keeps real differences in spread.", "Mempertahankan perbedaan sebaran yang nyata."),
            ("The widest variable dominates.", "Variabel dengan sebaran terlebar mendominasi."),
            code=f"pm.{fn}(df, k={k}, standardize=False)",
        ),
        _opt(
            "C",
            ("Scale by the range (0 to 1)", "Skalakan dengan rentang (0 sampai 1)"),
            (
                "you want equal weights but have skewed variables; Milligan & Cooper (1988) found range scaling "
                "recovered clusters best in their simulations.",
                "Anda ingin bobot setara tetapi variabelnya menceng; Milligan & Cooper (1988) menemukan "
                "penskalaan dengan rentang paling baik memulihkan klaster dalam simulasi mereka.",
            ),
            (
                "Equal weights, less affected by one long tail than z-scores.",
                "Bobot setara, kurang terpengaruh ekor panjang dibanding z-score.",
            ),
            (
                "One extreme value sets a variable's range.",
                "Satu nilai ekstrem menentukan rentang sebuah variabel.",
            ),
            code=f"pm.{fn}(df, k={k}, standardize='range')",
        ),
    ]
    return (
        Msg("standardize or not?", "distandardisasi atau tidak?"),
        Msg(
            "The variables were used on their own scales, and the widest spreads {r} times more than the narrowest, "
            "so it dominates the distances.",
            "Variabel dipakai dengan skala aslinya, dan yang sebarannya terlebar {r} kali lebih besar dari yang "
            "tersempit, sehingga mendominasi jarak.",
            r=f"{ratio:.1f}",
        ),
        options,
        "A",
        Msg(
            "With different units, unscaled distances mostly measure the variable with the biggest numbers "
            "(Milligan & Cooper, 1988).",
            "Dengan satuan yang berbeda, jarak tanpa penskalaan terutama mengukur variabel dengan angka terbesar "
            "(Milligan & Cooper, 1988).",
        ),
        Msg(
            "Refit with your choice and compare the profiles.",
            "Estimasi ulang dengan pilihan Anda dan bandingkan profilnya.",
        ),
        ["milligan_cooper_std", "hair"],
    )


def _dilemma_small(res: Result, k: int, method: str, by: dict[str, Result], _opt: Any) -> tuple[Any, ...]:
    fn = {"kmeans": "kmeans", "pam": "pam", "hierarchical": "hierarchical"}.get(method, "kmeans")
    options = [
        _opt(
            "A",
            ("Use fewer clusters", "Gunakan klaster yang lebih sedikit"),
            ("the small cluster has no clear meaning.", "klaster kecil itu tidak punya makna yang jelas."),
            ("Every cluster is big enough to describe.", "Setiap klaster cukup besar untuk digambarkan."),
            (
                "A rare but real group may be merged away.",
                "Kelompok yang jarang tetapi nyata bisa ikut tergabung.",
            ),
            code=f"pm.{fn}(df, k={max(2, k - 1)})",
        ),
        _opt(
            "B",
            ("Keep it as a niche segment", "Pertahankan sebagai segmen ceruk (niche)"),
            (
                "you can explain who these rows are (for example a small group of heavy buyers).",
                "Anda bisa menjelaskan siapa baris-baris itu (misalnya kelompok kecil pembeli berat).",
            ),
            ("Keeps a group that may matter.", "Mempertahankan kelompok yang mungkin penting."),
            ("Its profile rests on very few rows.", "Profilnya bertumpu pada sangat sedikit baris."),
        ),
        _opt(
            "C",
            ("Check the rows and try PAM", "Periksa baris-barisnya dan coba PAM"),
            (
                "the small cluster may be outliers or data errors.",
                "klaster kecil itu mungkin outlier atau salah input.",
            ),
            ("Separates real groups from odd rows.", "Memisahkan kelompok nyata dari baris yang janggal."),
            ("Takes an extra look at the data.", "Butuh pemeriksaan data tambahan."),
            code=f"pm.pam(df, k={k})",
        ),
    ]
    return (
        Msg("a very small cluster", "klaster yang sangat kecil"),
        Msg(
            "At least one cluster has fewer than 5 rows or under 5% of the sample.",
            "Paling sedikit satu klaster memiliki kurang dari 5 baris atau kurang dari 5% sampel.",
        ),
        options,
        "A",
        Msg(
            "A tiny cluster is more often a few unusual rows than a segment you can use; merge it unless you can "
            "explain it (Hair et al., 2019).",
            "Klaster yang sangat kecil lebih sering hanya beberapa baris yang tidak biasa daripada segmen yang bisa "
            "dipakai; gabungkan kecuali Anda bisa menjelaskannya (Hair et al., 2019).",
        ),
        Msg(
            "Look at who is in the small cluster before deciding.",
            "Lihat siapa saja di klaster kecil sebelum memutuskan.",
        ),
        ["hair", "kaufman_rousseeuw"],
    )


def _dilemma_mixed(res: Result, k: int, method: str, by: dict[str, Result], _opt: Any) -> tuple[Any, ...]:
    options = [
        _opt(
            "A",
            ("PAM with the Gower distance", "PAM dengan jarak Gower"),
            (
                "the category columns are real variables (gender, region, product type).",
                "kolom kategori adalah variabel nyata (jenis kelamin, daerah, jenis produk).",
            ),
            (
                "Uses every column; medoids are real, typical cases.",
                "Memakai semua kolom; medoid adalah kasus nyata yang khas.",
            ),
            (
                "Gower gives each column equal weight, which you should mention.",
                "Gower memberi setiap kolom bobot setara, yang perlu Anda sebutkan.",
            ),
            code=f"pm.pam(df, k={k}, metric='gower')",
            writeup=(
                "Because the variables were of mixed types, PAM with the Gower distance was used (Gower, 1971).",
                "Karena jenis variabel bercampur, digunakan PAM dengan jarak Gower (Gower, 1971).",
            ),
        ),
        _opt(
            "B",
            ("Hierarchical clustering with the Gower distance", "Klaster hierarki dengan jarak Gower"),
            ("you want to see the tree of groups.", "Anda ingin melihat pohon kelompok."),
            ("A dendrogram of mixed data.", "Dendrogram untuk data campuran."),
            (
                "Only average, complete, single or McQuitty linkage fit a Gower distance.",
                "Hanya linkage average, complete, single, atau McQuitty yang cocok untuk jarak Gower.",
            ),
            code=f"pm.hierarchical(df, k={k}, metric='gower', method='average')",
        ),
        _opt(
            "C",
            ("Leave the columns out", "Tinggalkan kolom tersebut"),
            (
                "they are IDs or names, or you will use them later to describe the clusters.",
                "kolom itu ID atau nama, atau akan dipakai nanti untuk menggambarkan klaster.",
            ),
            (
                "Simple; the categories can still validate the clusters.",
                "Sederhana; kategori masih bisa dipakai untuk memvalidasi klaster.",
            ),
            ("The clusters ignore those variables.", "Klaster mengabaikan variabel tersebut."),
        ),
    ]
    return (
        Msg("category columns", "kolom kategori"),
        Msg(
            "Some columns are not numbers and were left out of the clustering.",
            "Sebagian kolom bukan angka dan tidak diikutkan dalam pembentukan klaster.",
        ),
        options,
        None,
        Msg(
            "It depends on whether those columns should shape the groups (A or B) or describe them afterwards (C).",
            "Tergantung apakah kolom itu perlu membentuk kelompok (A atau B) atau menggambarkannya setelahnya (C).",
        ),
        Msg(
            "Decide which columns define the segments in your study.",
            "Tentukan kolom mana yang mendefinisikan segmen dalam penelitian Anda.",
        ),
        ["gower1971", "kaufman_rousseeuw"],
    )


def _dilemma_correlated(
    res: Result, k: int, method: str, by: dict[str, Result], _opt: Any
) -> tuple[Any, ...]:
    pairs = res.details.get("pairs", [])
    options = [
        _opt(
            "A",
            ("Keep one variable of each pair", "Pertahankan satu variabel dari setiap pasangan"),
            ("the two measure the same idea.", "keduanya mengukur gagasan yang sama."),
            (
                "Every idea counts once; simple to explain.",
                "Setiap gagasan dihitung sekali; mudah dijelaskan.",
            ),
            (
                "You lose the part the dropped variable adds.",
                "Anda kehilangan bagian yang ditambahkan variabel yang dibuang.",
            ),
        ),
        _opt(
            "B",
            ("Average each pair into one score", "Rata-ratakan setiap pasangan menjadi satu skor"),
            ("they are items of the same construct.", "keduanya item dari konstruk yang sama."),
            (
                "Keeps both and counts the idea once.",
                "Mempertahankan keduanya dan menghitung gagasan itu sekali.",
            ),
            (
                "Check that the items belong together (for example with a reliability check).",
                "Pastikan item memang satu kelompok (misalnya dengan uji reliabilitas).",
            ),
        ),
        _opt(
            "C",
            ("Cluster on principal component scores", "Bentuk klaster dari skor komponen utama"),
            (
                "many variables overlap in several ways.",
                "banyak variabel tumpang tindih dengan berbagai cara.",
            ),
            ("Removes the overlap in one step.", "Menghilangkan tumpang tindih dalam satu langkah."),
            (
                "Components are harder to name, so profile on the original variables.",
                "Komponen lebih sulit diberi nama, jadi buat profil dari variabel asli.",
            ),
        ),
        _opt(
            "D",
            ("Use the Mahalanobis distance", "Gunakan jarak Mahalanobis"),
            (
                "you want to keep every variable as it is.",
                "Anda ingin mempertahankan semua variabel apa adanya.",
            ),
            (
                "Distances take out what the variables share, so no idea counts twice.",
                "Jarak menghilangkan bagian yang sama-sama diukur variabel, sehingga tidak ada gagasan yang "
                "dihitung dua kali.",
            ),
            (
                "Works with PAM or hierarchical clustering, not k-means; it also gives every direction equal weight.",
                "Hanya untuk PAM atau klaster hierarki, bukan k-means; jarak ini juga memberi bobot setara ke semua "
                "arah.",
            ),
            code=f"pm.pam(df, k={k}, metric='mahalanobis')",
        ),
    ]
    return (
        Msg("overlapping variables", "variabel yang tumpang tindih"),
        Msg(
            "Strongly correlated pairs: {p}. What they share is counted twice in the distances.",
            "Pasangan yang berkorelasi kuat: {p}. Hal yang sama-sama mereka ukur dihitung dua kali dalam jarak.",
            p="; ".join(f"{a} & {b} (r = {v:.2f})" for a, b, v in pairs),
        ),
        options,
        None,
        Msg(
            "Which fix is right depends on whether the pair measures one idea (A or B), many variables overlap (C), "
            "or you need to keep every variable (D) (Hair et al., 2019).",
            "Perbaikan yang tepat bergantung pada apakah pasangan itu mengukur satu gagasan (A atau B), banyak "
            "variabel saling tumpang tindih (C), atau Anda perlu mempertahankan semua variabel (D) (Hair et al., "
            "2019).",
        ),
        Msg(
            "Decide from theory which variables measure the same idea.",
            "Tentukan dari teori variabel mana yang mengukur gagasan yang sama.",
        ),
        ["hair"],
    )


def _dilemma_simple(topic: str) -> Any:
    def build(res: Result, k: int, method: str, by: dict[str, Result], _opt: Any) -> tuple[Any, ...]:
        if topic == "cluster_inversions":
            options = [
                _opt(
                    "A",
                    ("Switch to Ward's method (ward.D2)", "Beralih ke metode Ward (ward.D2)"),
                    (
                        "you want compact, similar-sized clusters.",
                        "Anda ingin klaster yang padat dan berukuran mirip.",
                    ),
                    (
                        "A tree without reversals; the most used method.",
                        "Pohon tanpa pembalikan; metode yang paling banyak dipakai.",
                    ),
                    ("Tends to make clusters of similar size.", "Cenderung membuat klaster berukuran mirip."),
                    code=f"pm.hierarchical(df, k={k}, method='ward.D2')",
                ),
                _opt(
                    "B",
                    ("Switch to average linkage", "Beralih ke average linkage"),
                    ("clusters may differ in size or shape.", "klaster mungkin berbeda ukuran atau bentuk."),
                    (
                        "No reversals; works with any distance.",
                        "Tanpa pembalikan; cocok untuk jarak apa pun.",
                    ),
                    ("Less compact clusters than Ward.", "Klaster kurang padat dibanding Ward."),
                    code=f"pm.hierarchical(df, k={k}, method='average')",
                ),
            ]
            return (
                Msg("reversals in the tree", "pembalikan pada pohon"),
                Msg(
                    "The centroid or median linkage produced joins lower than earlier ones.",
                    "Linkage centroid atau median menghasilkan penggabungan yang lebih rendah dari sebelumnya.",
                ),
                options,
                "A",
                Msg(
                    "Ward's method and average linkage never produce reversals (Legendre & Legendre, 2012).",
                    "Metode Ward dan average linkage tidak pernah menghasilkan pembalikan (Legendre & Legendre, 2012).",
                ),
                Msg(
                    "Refit and look at the dendrogram again.", "Estimasi ulang dan lihat dendrogramnya lagi."
                ),
                ["legendre_numerical", "murtagh_legendre"],
            )
        options = [
            _opt(
                "A",
                ("Keep the complete rows", "Pertahankan baris yang lengkap"),
                ("the missing values look random.", "nilai yang hilang tampak acak."),
                ("Simple and transparent.", "Sederhana dan transparan."),
                (
                    "Fewer rows; a segment may be under-represented.",
                    "Baris berkurang; sebuah segmen bisa kurang terwakili.",
                ),
            ),
            _opt(
                "B",
                ("Fill in the missing values first", "Isi nilai yang hilang terlebih dahulu"),
                (
                    "many rows are lost or the missing rows differ from the rest.",
                    "banyak baris hilang atau baris yang hilang berbeda dari yang lain.",
                ),
                ("Keeps every row.", "Semua baris tetap dipakai."),
                (
                    "The filled-in values are guesses; say how you made them.",
                    "Nilai yang diisi adalah tebakan; jelaskan cara membuatnya.",
                ),
            ),
        ]
        return (
            Msg("rows lost to missing values", "baris yang hilang karena nilai kosong"),
            Msg(
                "More than 5% of the rows were left out because of missing values.",
                "Lebih dari 5% baris ditinggalkan karena nilai yang hilang.",
            ),
            options,
            None,
            Msg(
                "It depends on why the values are missing, which the data alone cannot show.",
                "Tergantung mengapa nilai itu hilang, yang tidak bisa ditunjukkan oleh data saja.",
            ),
            Msg(
                "Compare the left-out rows with the rest on the variables they do have.",
                "Bandingkan baris yang ditinggalkan dengan sisanya pada variabel yang tersedia.",
            ),
            ["hair"],
        )

    return build


_DILEMMAS: dict[str, Any] = {
    "cluster_k_agreement": _dilemma_k,
    "cluster_silhouette": _dilemma_weak,
    "cluster_outliers": _dilemma_method,
    "cluster_stability": _dilemma_method,
    "cluster_scales": _dilemma_scales,
    "cluster_small": _dilemma_small,
    "cluster_mixed": _dilemma_mixed,
    "cluster_correlated": _dilemma_correlated,
    "cluster_inversions": _dilemma_simple("cluster_inversions"),
    "cluster_missing": _dilemma_simple("cluster_missing"),
}

_LINK_MSGS: dict[str, Msg] = {
    "cluster_silhouette": Msg(
        "The clusters are weakly separated (average silhouette); describe them as tendencies.",
        "Klaster terpisah dengan lemah (rata-rata silhouette); gambarkan sebagai kecenderungan.",
    ),
    "cluster_outliers": Msg(
        "Some rows are outliers; compare with PAM (pm.pam).",
        "Ada baris outlier; bandingkan dengan PAM (pm.pam).",
    ),
    "cluster_stability": Msg(
        "k-means changes with the seed; raise n_init or compare with PAM.",
        "k-means berubah menurut seed; naikkan n_init atau bandingkan dengan PAM.",
    ),
    "cluster_scales": Msg(
        "The variables were not standardized although their spreads differ a lot.",
        "Variabel tidak distandardisasi walau sebarannya sangat berbeda.",
    ),
    "cluster_small": Msg(
        "At least one cluster is very small; check those rows.",
        "Paling sedikit satu klaster sangat kecil; periksa baris-barisnya.",
    ),
    "cluster_mixed": Msg(
        "Category columns were left out; use metric='gower' if they should count.",
        "Kolom kategori tidak diikutkan; gunakan metric='gower' jika kolom itu perlu dihitung.",
    ),
    "cluster_correlated": Msg(
        "Some variables are strongly correlated, so their shared idea counts twice.",
        "Sebagian variabel berkorelasi kuat, sehingga gagasan yang sama dihitung dua kali.",
    ),
    "cluster_inversions": Msg(
        "The tree has reversals; prefer ward.D2 or average linkage.",
        "Pohon memiliki pembalikan; utamakan linkage ward.D2 atau average.",
    ),
    "cluster_missing": Msg(
        "Many rows were left out for missing values.",
        "Banyak baris ditinggalkan karena nilai yang hilang.",
    ),
}

register_advice("cluster", list(_KEYS), _advise_cluster)


# ---------------------------------------------------------------------------------------------------
# Plots (matplotlib is imported only when a plot is drawn)
# ---------------------------------------------------------------------------------------------------


def _axes(ax: Any = None, figsize: tuple[float, float] = (6.0, 4.0)) -> tuple[Any, Any]:
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


def _as_choose(obj: ChooseKResult | ClusterResult) -> ChooseKResult:
    if isinstance(obj, ChooseKResult):
        return obj
    if isinstance(obj, ClusterResult) and obj.choose_k is not None:
        return obj.choose_k
    raise TypeError("Expected the result of pm.choose_k(), or a fit made with k=None.")


def plot_elbow(res: ChooseKResult | ClusterResult, ax: Any = None) -> Any:
    """Elbow plot: total within-cluster sum of squares against k, with the elbow and the suggested k marked."""
    res = _as_choose(res)
    if "wss" not in res.table:
        raise ValueError("The elbow plot needs Euclidean distances; this choice of k used another distance.")
    fig, ax = _axes(ax)
    t = res.table["wss"].dropna()
    t = t.loc[[k for k in t.index if k == 1 or k in res.k_range]]
    ax.plot(t.index, t.to_numpy(), marker="o", color="#3b6ea5")
    if "elbow" in res.best:
        e = res.best["elbow"]
        ax.axvline(e, linestyle="--", color="#888888", label=f"elbow k = {e}")
    ax.axvline(res.recommended, linestyle=":", color="#c0504d", label=f"suggested k = {res.recommended}")
    ax.set_xlabel("Number of clusters k")
    ax.set_ylabel("Total within-cluster sum of squares")
    ax.set_title("Elbow plot")
    ax.legend()
    return fig


def plot_gap(res: ChooseKResult | ClusterResult, ax: Any = None) -> Any:
    """Gap statistic against k with error bars of one simulation standard error."""
    res = _as_choose(res)
    if "gap" not in res.table:
        raise ValueError("No gap statistic was computed (gap_B=0 or a distance other than Euclidean).")
    fig, ax = _axes(ax)
    t = res.table.dropna(subset=["gap"])
    ax.errorbar(t.index, t["gap"], yerr=t["gap_se"], marker="o", capsize=3, color="#3b6ea5")
    ax.axvline(
        res.best["gap"],
        linestyle="--",
        color="#c0504d",
        label=f"gap ({res.gap_method}) k = {res.best['gap']}",
    )
    ax.set_xlabel("Number of clusters k")
    ax.set_ylabel("Gap statistic")
    ax.set_title(f"Gap statistic (B = {res.gap_B})")
    ax.legend()
    return fig


def _plot_criteria(res: ChooseKResult, only: tuple[str, ...] | None = None) -> Any:
    import matplotlib.pyplot as plt

    cols = [
        c for c in ("wss", "avg_silhouette", "calinski_harabasz", "davies_bouldin", "gap") if c in res.table
    ]
    if only:
        cols = [c for c in cols if c in only]
    titles = {
        "wss": "Within SS (elbow)",
        "avg_silhouette": "Average silhouette (higher = better)",
        "calinski_harabasz": "Calinski-Harabasz (higher = better)",
        "davies_bouldin": "Davies-Bouldin (lower = better)",
        "gap": "Gap statistic",
    }
    fig, axes = plt.subplots(1, len(cols), figsize=(4.0 * len(cols), 3.5), squeeze=False)
    for ax, c in zip(axes[0], cols, strict=True):
        t = res.table[c].dropna()
        ax.plot(t.index, t.to_numpy(), marker="o", color="#3b6ea5")
        ax.axvline(res.recommended, linestyle=":", color="#c0504d")
        ax.set_title(titles[c], fontsize=9)
        ax.set_xlabel("k")
    fig.tight_layout()
    return fig


def plot_silhouette(fit: ClusterResult, ax: Any = None) -> Any:
    """Silhouette plot: one bar per row, sorted within each cluster, with the average as a dashed line."""
    fig, ax = _axes(ax, (6.0, max(3.0, min(10.0, fit.n * 0.06))))
    sil = fit.silhouette
    y = 0
    colors = _palette(fit.k)
    ticks = []
    for c in range(1, fit.k + 1):
        w = np.sort(sil.loc[sil["cluster"] == c, "width"].to_numpy())
        ax.barh(np.arange(y, y + len(w)), w, height=1.0, color=colors[c - 1], edgecolor="none")
        ticks.append(y + len(w) / 2)
        y += len(w) + 2
    ax.axvline(
        fit.avg_silhouette, linestyle="--", color="#c0504d", label=f"average = {fit.avg_silhouette:.2f}"
    )
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"Cluster {c}" for c in range(1, fit.k + 1)])
    ax.set_xlabel("Silhouette width")
    ax.set_title("Silhouette plot")
    ax.legend(loc="lower right")
    return fig


def plot_dendrogram(fit: ClusterResult, ax: Any = None, labels: bool = True) -> Any:
    """Dendrogram of a hierarchical clustering, with the cut that gives k clusters."""
    if fit.method != "hierarchical":
        raise ValueError("A dendrogram exists only for hierarchical clustering: use pm.hierarchical(...).")
    from scipy.cluster.hierarchy import dendrogram

    fig, ax = _axes(ax, (8.0, 4.5))
    prep = fit._prep
    assert prep is not None  # noqa: S101
    names = [str(i) for i in prep.frame.index] if labels else None
    dendrogram(
        fit.details["scipy_linkage"],
        ax=ax,
        labels=names,
        color_threshold=fit.details["cut_height"],
        leaf_font_size=7,
    )
    ax.axhline(fit.details["cut_height"], linestyle="--", color="#c0504d", label=f"cut for k = {fit.k}")
    ax.set_ylabel("Height")
    ax.set_title(f"Dendrogram ({fit.details['linkage']} linkage)")
    ax.legend()
    return fig


def _palette(k: int) -> list[str]:
    base = [
        "#3b6ea5",
        "#c0504d",
        "#9bbb59",
        "#8064a2",
        "#f79646",
        "#4bacc6",
        "#7f7f7f",
        "#b5a33f",
        "#d16ba5",
        "#2f9e8f",
    ]
    return [base[i % len(base)] for i in range(k)]


def _coordinates(fit: ClusterResult) -> tuple[np.ndarray, tuple[float, float]]:
    """First two principal components (or principal coordinates of the distances for Gower)."""
    prep = fit._prep
    assert prep is not None  # noqa: S101
    if prep.z is not None and fit.metric != "gower":
        xs = prep.z - prep.z.mean(0)
        u, s, _ = np.linalg.svd(xs, full_matrices=False)
        share = s**2 / (s**2).sum()
        coords = u * s
    else:
        assert fit._d is not None  # noqa: S101
        n = fit._d.shape[0]
        j = np.eye(n) - np.ones((n, n)) / n
        b = -0.5 * j @ (fit._d**2) @ j
        vals, vecs = np.linalg.eigh(b)
        order = np.argsort(vals)[::-1]
        vals, vecs = vals[order], vecs[:, order]
        pos = np.clip(vals, 0, None)
        share = pos / pos.sum() if pos.sum() > 0 else pos
        coords = vecs * np.sqrt(pos)
    if coords.shape[1] < 2:
        coords = np.column_stack([coords[:, 0], np.zeros(len(coords))])
        share = np.append(share, 0.0)
    return coords[:, :2], (float(share[0]), float(share[1]))


def plot_clusters(fit: ClusterResult, ax: Any = None, labels: bool = False) -> Any:
    """Scatter of the rows on the first two principal components, coloured by cluster.

    For the Gower distance the axes are principal coordinates (classical
    multidimensional scaling) of the distances.
    """
    fig, ax = _axes(ax, (6.5, 5.0))
    coords, share = _coordinates(fit)
    lab = fit.labels.dropna().to_numpy(dtype=int)
    colors = _palette(fit.k)
    for c in range(1, fit.k + 1):
        m = lab == c
        ax.scatter(coords[m, 0], coords[m, 1], s=28, color=colors[c - 1], label=f"Cluster {c}", alpha=0.85)
        ax.scatter(
            coords[m, 0].mean(),
            coords[m, 1].mean(),
            marker="X",
            s=140,
            color=colors[c - 1],
            edgecolor="black",
        )
    if labels and fit._prep is not None:
        for (x0, y0), name in zip(coords, fit._prep.frame.index, strict=True):
            ax.annotate(str(name), (x0, y0), fontsize=6, alpha=0.7)
    word = "PC" if fit.metric != "gower" else "Coordinate "
    ax.set_xlabel(f"{word}1 ({share[0]:.0%} of variation)")
    ax.set_ylabel(f"{word}2 ({share[1]:.0%} of variation)")
    ax.set_title(f"{fit.method_name[0]}, k = {fit.k}")
    ax.legend(fontsize=8)
    return fig


# ---------------------------------------------------------------------------------------------------
# Validation on outside variables
# ---------------------------------------------------------------------------------------------------


def _welch_anova(groups: list[np.ndarray]) -> tuple[float, float, float, float]:
    """Welch's one-way ANOVA (R's oneway.test(var.equal = FALSE)): F, df1, df2, p."""
    from scipy import stats

    k = len(groups)
    n = np.array([len(g) for g in groups], dtype=float)
    m = np.array([g.mean() for g in groups])
    v = np.array([g.var(ddof=1) for g in groups])
    w = n / v
    mw = (w * m).sum() / w.sum()
    tmp = ((1 - w / w.sum()) ** 2 / (n - 1)).sum() / (k**2 - 1)
    f = ((w * (m - mw) ** 2).sum() / (k - 1)) / (1 + 2 * (k - 2) * tmp)
    df2 = 1 / (3 * tmp)
    p = float(stats.f.sf(f, k - 1, df2))
    return float(f), float(k - 1), float(df2), p


def _eta_word(eta2: float) -> Text:
    if eta2 >= 0.14:
        return ("large", "besar")
    if eta2 >= 0.06:
        return ("medium", "sedang")
    if eta2 >= 0.01:
        return ("small", "kecil")
    return ("negligible", "sangat kecil")


def _v_word(v: float) -> Text:
    if v >= 0.5:
        return ("large", "besar")
    if v >= 0.3:
        return ("medium", "sedang")
    if v >= 0.1:
        return ("small", "kecil")
    return ("negligible", "sangat kecil")


def _compare(fit: ClusterResult, data: Any, columns: Sequence[str] | None, alpha: float) -> MethodReport:
    from scipy import stats

    from ._compat import check_alpha
    from ._result import p_phrase

    alpha = check_alpha(alpha)
    df = _as_frame(data)
    if not all(isinstance(c, str) for c in df.columns):
        df = df.rename(columns=str)
    if columns is None:
        cols = [str(c) for c in df.columns if c not in fit.columns]
    else:
        cols = [columns] if isinstance(columns, str) else list(columns)
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise KeyError(
                f"Column(s) {missing} are not in the data. The data has: {', '.join(map(str, df.columns))}."
            )
    used = [c for c in cols if c in fit.columns]
    if used:
        raise ValueError(
            f"Column(s) {used} were used to form the clusters. Testing them is circular: the clusters were built "
            "to differ on them, so the p-values would be tiny even for random data. Compare the clusters on other "
            "variables (for example sales, satisfaction or region)."
        )
    if not cols:
        raise ValueError(
            "No other variables to compare: pass columns=[...] with variables not used for clustering."
        )
    labels = fit.labels.reindex(df.index)
    if labels.isna().all():
        raise ValueError(
            "None of the rows of data match the rows that were clustered. Pass the same DataFrame (same index) "
            "that you clustered, with the extra variables."
        )
    rows = []
    results: list[Result] = []
    for col in cols:
        ok = labels.notna() & df[col].notna()
        lab = labels[ok].astype(int).to_numpy()
        val = df.loc[ok, col]
        ks = sorted(set(lab.tolist()))
        if _is_numeric(val):
            groups = [val.to_numpy(dtype=float)[lab == c] for c in ks]
            groups = [g for g in groups if len(g) > 0]
            if len(groups) < 2 or any(len(g) < 2 for g in groups):
                raise ValueError(f"{col}: every cluster needs at least 2 rows with a value to compare.")
            f, p = stats.f_oneway(*groups)
            allv = np.concatenate(groups)
            sst = float(((allv - allv.mean()) ** 2).sum())
            ssb = float(sum(len(g) * (g.mean() - allv.mean()) ** 2 for g in groups))
            eta2 = ssb / sst if sst > 0 else float("nan")
            if all(g.var(ddof=1) > 0 for g in groups):
                wf, _, wd2, wp = _welch_anova(groups)
            else:
                wf = wd2 = wp = float("nan")
            h, hp = stats.kruskal(*groups)
            df1, df2 = len(groups) - 1, len(allv) - len(groups)
            means = {f"mean Cluster {c}": float(g.mean()) for c, g in zip(ks, groups, strict=True)}
            rows.append(
                {
                    "variable": col,
                    "test": "ANOVA",
                    "statistic": float(f),
                    "df1": float(df1),
                    "df2": float(df2),
                    "p_value": float(p),
                    "effect": eta2,
                    "effect_name": "eta squared",
                    "welch_F": wf,
                    "welch_df2": wd2,
                    "welch_p": wp,
                    "kruskal_H": float(h),
                    "kruskal_p": float(hp),
                    **means,
                }
            )
            word = _eta_word(eta2)
            sig = p < alpha
            hi = max(means, key=lambda m: means[m]).replace("mean ", "")
            lo = min(means, key=lambda m: means[m]).replace("mean ", "")
            verdict = (
                f"{col} {'differs' if sig else 'does not clearly differ'} between the clusters: ANOVA "
                f"F({df1}, {df2}) = {_fmt(f)}, {p_phrase(p)}; eta squared = {_fmt(eta2)} ({word[0]} by Cohen's "
                f"1988 guide: .01 small, .06 medium, .14 large). Highest in {hi}, lowest in {lo}. Welch's ANOVA "
                f"{p_phrase(wp)}; Kruskal-Wallis {p_phrase(hp)}.",
                f"{col} {'berbeda' if sig else 'tidak jelas berbeda'} antarklaster: ANOVA F({df1}, {df2}) = "
                f"{_fmt(f)}, {p_phrase(p)}; eta squared = {_fmt(eta2)} ({word[1]} menurut pedoman Cohen 1988: "
                f".01 kecil, .06 sedang, .14 besar). Tertinggi di {hi.replace('Cluster', 'Klaster')}, terendah di "
                f"{lo.replace('Cluster', 'Klaster')}. Welch's ANOVA {p_phrase(wp)}; Kruskal-Wallis {p_phrase(hp)}.",
            )
            stat, sname, pv = float(f), "F", float(p)
        else:
            tab = pd.crosstab(lab, val.astype(str))
            if tab.shape[0] < 2 or tab.shape[1] < 2:
                raise ValueError(f"{col}: needs at least two clusters and two categories to compare.")
            chi2, p, dof, expected = stats.chi2_contingency(tab.to_numpy(), correction=tab.shape == (2, 2))
            v = float(np.sqrt(chi2 / (tab.to_numpy().sum() * (min(tab.shape) - 1))))
            low_exp = float((expected < 5).mean())
            rows.append(
                {
                    "variable": col,
                    "test": "chi-squared",
                    "statistic": float(chi2),
                    "df1": float(dof),
                    "df2": float("nan"),
                    "p_value": float(p),
                    "effect": v,
                    "effect_name": "Cramer's V",
                    "low_expected_share": low_exp,
                }
            )
            word = _v_word(v)
            sig = p < alpha
            warn: Text = (
                (
                    f" {low_exp:.0%} of the expected counts are below 5, so the p-value is rough.",
                    f" {low_exp:.0%} frekuensi harapan di bawah 5, sehingga p-value hanya perkiraan kasar.",
                )
                if low_exp > 0.2
                else ("", "")
            )
            verdict = (
                f"{col} {'differs' if sig else 'does not clearly differ'} between the clusters: chi-squared({dof}) "
                f"= {_fmt(chi2)}, {p_phrase(p)}; Cramer's V = {_fmt(v)} ({word[0]} by Cohen's 1988 guide: .1 small, "
                f".3 medium, .5 large)." + warn[0],
                f"{col} {'berbeda' if sig else 'tidak jelas berbeda'} antarklaster: chi-square({dof}) = "
                f"{_fmt(chi2)}, {p_phrase(p)}; Cramer's V = {_fmt(v)} ({word[1]} menurut pedoman Cohen 1988: .1 "
                f"kecil, .3 sedang, .5 besar)." + warn[1],
            )
            stat, sname, pv = float(chi2), "chi-squared", float(p)
        results.append(
            bi_result(
                key="cluster_external",
                outcome="differ" if sig else "same",
                test=(f"Clusters compared on {col}", f"Klaster dibandingkan pada {col}"),
                checks=(
                    f"Whether the clusters differ on {col}, a variable not used to form them.",
                    f"Apakah klaster berbeda pada {col}, variabel yang tidak dipakai membentuknya.",
                ),
                verdict=verdict,
                meaning=(
                    "A difference on an outside variable supports the clusters as meaningful (Ketchen & Shook, "
                    "1996)."
                    if sig
                    else "This variable does not separate the clusters; that is fine if theory did not expect it to.",
                    "Perbedaan pada variabel luar mendukung bahwa klaster bermakna (Ketchen & Shook, 1996)."
                    if sig
                    else "Variabel ini tidak membedakan klaster; itu wajar jika teori memang tidak mengharapkannya.",
                ),
                next_step=(
                    "Report the test and the effect size with the cluster profiles.",
                    "Laporkan uji dan ukuran efeknya bersama profil klaster.",
                ),
                problem=False if sig else None,
                statistic=stat,
                p_value=pv,
                alpha=alpha,
                statistic_name=sname,
            )
        )
    table = pd.DataFrame(rows).set_index("variable")
    return MethodReport(
        title="Checks: clusters compared on other variables",
        title_id="Pemeriksaan: klaster dibandingkan pada variabel lain",
        results=results,
        method=("Validating clusters on outside variables", "Validasi klaster pada variabel luar"),
        about=(
            "If the clusters are real, they should also differ on variables that were not used to form them, in "
            "ways that theory expects. Here a p-value is fair, because these variables did not shape the clusters.",
            "Jika klaster itu nyata, klaster juga seharusnya berbeda pada variabel yang tidak dipakai membentuknya, "
            "sesuai harapan teori. Di sini p-value sah, karena variabel tersebut tidak ikut membentuk klaster.",
        ),
        sections=[
            Section(
                title=("Tests by variable", "Uji per variabel"),
                lines=[
                    (
                        f"{len(cols)} variable(s) compared across {fit.k} clusters.",
                        f"{len(cols)} variabel dibandingkan di antara {fit.k} klaster.",
                    )
                ],
                table=table[["test", "statistic", "df1", "df2", "p_value", "effect"]],
                table_id_columns={"test": "uji", "statistic": "statistik", "effect": "efek"},
            )
        ],
        tables={"compare": table},
        fitted=fit,
    )


def plot_profiles(fit: ClusterResult, ax: Any = None) -> Any:
    """Profile ("snake") plot: each cluster's mean on every variable, in standard deviations from the overall mean.

    A line above 0 means the cluster is above average on that variable. Only
    numeric variables are drawn.
    """
    z_cols = [c for c in fit.profiles.columns if str(c).startswith("z_")]
    if not z_cols:
        raise ValueError(
            "A profile plot needs numeric variables; these clusters were formed on category columns only."
        )
    fig, ax = _axes(ax, (max(5.0, 1.2 * len(fit.profiles) + 2), 4.0))
    colors = _palette(fit.k)
    xs = np.arange(len(fit.profiles))
    for c, col in enumerate(z_cols):
        ax.plot(
            xs, fit.profiles[col].to_numpy(dtype=float), marker="o", color=colors[c], label=f"Cluster {c + 1}"
        )
    ax.axhline(0, color="#888888", linewidth=0.8)
    ax.axhline(0.5, color="#bbbbbb", linewidth=0.6, linestyle=":")
    ax.axhline(-0.5, color="#bbbbbb", linewidth=0.6, linestyle=":")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(i) for i in fit.profiles.index], rotation=30, ha="right")
    ax.set_ylabel("Cluster mean (SD from overall mean)")
    ax.set_title("Cluster profiles")
    ax.legend(fontsize=8)
    return fig
