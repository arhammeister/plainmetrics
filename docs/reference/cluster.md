# Cluster analysis reference

Module `plainmetrics.cluster`; the main functions are also available as `pm.kmeans`, `pm.hierarchical`,
`pm.pam` and `pm.choose_k`. Recipes: [how-to](../how-to/cluster.md). Background and thresholds:
[explanation](../explanation/cluster.md).

All numbers are checked against R 4.3.3 (`stats::kmeans`, `hclust`, `cutree`, `cophenetic`), the `cluster`
package 2.1.6 (`pam`, `silhouette`, `clusGap`, `maxSE`, `daisy`, `agnes`/`coef.hclust`) and `factoextra` 1.0.7
(`hcut`, `fviz_nbclust`).

## Common arguments

| Argument | Meaning |
|---|---|
| `data` | A pandas DataFrame (one row per case, one column per variable), a 2-D numpy array (columns are named `x1`, `x2`, ...), a Series or a dict of columns. |
| `columns` | List of column names to cluster on (or one name). Default: every numeric column (text and category columns are left out and reported in the `cluster_mixed` check); with `metric="gower"`, every column. |
| `standardize` | `True` or `"z"` (default): z-scores, `(x - mean) / sd` with the sample standard deviation, as R's `scale()`. `"range"`: rescale to 0-1, `(x - min) / (max - min)` (Milligan & Cooper, 1988). `False`: no rescaling. Ignored with the Gower distance, which scales each numeric column by its range. |
| `k` | Number of clusters, a whole number from 2 to n - 1. `None` chooses it with `choose_k()` (the result is kept in `fit.choose_k`). |
| `k_range`, `gap_B` | Used only when `k=None`: the values of k to try (default `range(2, 11)`) and the number of reference data sets for the gap statistic (default 100). |
| `seed` | Whole number for the random parts (k-means starts, gap reference data, silhouette sampling for very large data). `None` draws one and stores it in `details["seed"]`. |

Rows with a missing value in any clustering column are left out (their label is `<NA>`); they are counted in the
`cluster_missing` check.

## `kmeans(data, k=None, *, columns=None, standardize=True, n_init=25, max_iter=100, seed=None, algorithm="hartigan-wong", init="k-means++", stability_runs=5, k_range=range(2, 11), gap_B=100)`

k-means clustering on the Euclidean distance.

- `n_init`: random starts; the start with the lowest total within-cluster sum of squares is kept.
- `max_iter`: most update rounds per start.
- `algorithm`: `"hartigan-wong"` (default, like R): Lloyd's update rounds, then Hartigan's single-row moves
  until no move lowers the within-cluster sum of squares. This gives the same stopping rule as R's
  Hartigan-Wong algorithm, but it is not the AS 136 Fortran line by line, so the path to the solution differs;
  with enough starts both reach the same best solution. `"lloyd"`: update rounds only.
- `init`: `"k-means++"` (Arthur & Vassilvitskii, 2007) or `"random"` (k distinct rows, as R).
- `stability_runs`: refit with this many other seeds (`seed + 1`, `seed + 2`, ...) and compare each labelling with
  the adjusted Rand index; `0` skips it.

Returns a [`ClusterResult`](#clusterresult).

## `hierarchical(data, k=None, *, columns=None, method="ward.D2", metric="euclidean", standardize=True, k_range=range(2, 11), gap_B=100, seed=None)`

Agglomerative hierarchical clustering, a port of R's `hclust` Fortran (same merge order, ties and heights), cut
into `k` groups numbered like R's `cutree` (in order of first appearance in the data).

- `method`: `"ward.D2"` (Ward's criterion on Euclidean distances), `"ward.D"`, `"complete"`, `"average"`
  (UPGMA), `"single"`, `"mcquitty"` (WPGMA), `"median"` (WPGMC), `"centroid"` (UPGMC). As in R, the update
  formula is applied to the distances you give, so `"centroid"` and `"median"` on plain (unsquared) distances can
  give reversals.
- `metric`: `"euclidean"`, `"manhattan"`, `"maximum"`, `"correlation"` (1 - Pearson r between rows, as
  factoextra's `get_dist(method = "pearson")`), `"mahalanobis"` (distance that takes out what correlated
  variables share, using the covariance of all rows: `sqrt(mahalanobis(x, x[i, ], cov(x)))` in R) or `"gower"`.

Returns a `ClusterResult` whose `details` hold `linkage`, `metric`, `merge` (n - 1 by 2, R's coding: negative
numbers are single rows, positive numbers are earlier merges), `heights`, `order` (0-based leaf order of the
dendrogram), `scipy_linkage` (the same tree in scipy's format), `cophenetic_correlation`,
`agglomerative_coefficient` (`None` when the tree has reversals), `inversions` and `cut_height` (a height that
gives k groups).

## `pam(data, k=None, *, columns=None, metric="euclidean", standardize=True, k_range=range(2, 11), gap_B=100, seed=None)`

`metric` takes the same values as in `hierarchical()`. Partitioning around medoids, a port of `cluster::pam` (BUILD, then the original SWAP, `pamonce = 0`).

Returns a `ClusterResult` with `medoids` (the medoid rows, one per cluster) and `details["medoid_rows"]`
(0-based positions among the rows used), `details["medoid_labels"]` (their index labels),
`details["objective_build"]` and `details["objective_swap"]` (average distance of rows to their nearest medoid
after each step, R's `pam()$objective`) and `details["swaps"]`.

## `choose_k(data, k_range=range(2, 11), *, method="kmeans", columns=None, standardize=True, linkage="ward.D2", metric="euclidean", n_init=25, seed=None, gap_B=100, gap_method="firstSEmax", space_h0="scaledPCA", d_power=1, gap_n_init=10)`

Fits each k and computes five criteria.

- `method`: `"kmeans"`, `"hierarchical"` (with `linkage`) or `"pam"`.
- `metric`: with a distance other than Euclidean only the silhouette is computed.
- `gap_B`: reference data sets for the gap statistic (`0` skips it).
- `gap_method`: rule of `cluster::maxSE`: `"firstSEmax"` (default, as clusGap), `"Tibs2001SEmax"`,
  `"globalSEmax"`, `"firstmax"`, `"globalmax"`.
- `space_h0`: `"scaledPCA"` (uniform reference data in a box along the principal components, default) or
  `"original"` (along the variables).
- `d_power`: power of the distances in W_k (clusGap's `d.power`; 2 gives Tibshirani et al.'s squared distances).
- `gap_n_init`: k-means starts for each reference data set.

Returns a [`ChooseKResult`](#choosekresult).

## `ClusterResult`

| Attribute | Meaning |
|---|---|
| `method` | `"kmeans"`, `"hierarchical"` or `"pam"`. |
| `k`, `n`, `n_missing` | Clusters, rows used, rows left out. |
| `labels` | pandas Series (nullable integer) of cluster numbers 1..k on the index of your data. |
| `sizes` | Rows per cluster. |
| `centers` | Cluster means on the original scale (PAM: the medoid rows). Empty when every column is a category. |
| `centers_std` | Centres on the rescaled scale (z-scores, or 0-1 with `standardize="range"`), else `None`. |
| `profiles` | Rows: variables. Columns: `Cluster 1..k` means, `Overall` mean, and `z_Cluster 1..k` (cluster mean minus overall mean, in standard deviations). |
| `descriptions` | List of `(english, indonesian)` sentences, one per cluster ("high on" / "low on" = at least 0.5 SD from the overall mean; for category columns the most common value and its share). |
| `silhouette` | DataFrame per row: `cluster`, `neighbor`, `width`. For k-means on more than 5,000 rows it covers a random sample of 5,000 rows (`details["silhouette_sampled"]`). |
| `silhouette_clusters` | `size` and `avg_width` per cluster. |
| `avg_silhouette` | Average silhouette width. |
| `withinss`, `tot_withinss`, `betweenss`, `totss`, `between_ratio` | Sums of squares on the clustering scale (`None` for Gower). |
| `calinski_harabasz`, `davies_bouldin` | Quality indices (`None` for Gower). |
| `columns`, `standardized`, `scaling`, `metric`, `left_out` | What was used (`scaling` is `"z"`, `"range"` or `None`). |
| `details` | Method-specific numbers (see each function). For k-means: `n_init`, `algorithm`, `init`, `seed`, `max_iter`, `iterations`, `converged`, `start_sse` (within SS of every start), `share_best` (share of starts that reached the best), `stability_ari`. |
| `medoids` | PAM medoid rows, else `None`. |
| `choose_k` | The `ChooseKResult` when `k=None`, else `None`. |

| Method | Returns |
|---|---|
| `explain(level=None, language=None)` / `str(fit)` | The full reading and every check. `language="id"` for Bahasa Indonesia. |
| `summary(language=None)` | The reading with one line per check. |
| `report(alpha=0.05, checks=True)` | A `MethodReport` (also what `pm.explain(fit)` returns). |
| `checks()` | List of check `Result`s (see below). |
| `to_markdown()`, `_repr_html_()` | Markdown and notebook display. |
| `table(name)`, `tables()` | Tables by name: `sizes`, `profiles`, `centers`, `centers_std`, `center_distances`, `silhouette`, `silhouette_clusters`, `withinss`, `medoids`, `merges`, `choose_k` (those that apply). |
| `predict(new_data)` | Cluster of new rows: nearest centroid (k-means, hierarchical) or nearest medoid (PAM, also with Gower), on the same scale. Raises `KeyError` when a column is missing, `ValueError` for non-numeric values, and `ValueError` for hierarchical clustering with Gower (no centre). |
| `compare(data, columns=None, alpha=0.05)` | Validation on outside variables: numeric columns get one-way ANOVA with eta squared, Welch's ANOVA (as R's `oneway.test`) and Kruskal-Wallis; category columns get the chi-squared test (Yates' correction for 2 x 2 tables, as R's `chisq.test`) with Cramer's V. Returns a `MethodReport` with table `compare`. Raises `ValueError` for clustering variables (circular), when no row matches, when a cluster has fewer than 2 values, or when a category column has one value; `KeyError` for missing columns. |
| `center_distances()` | DataFrame of distances between cluster centres on the clustering scale (k-means, hierarchical: Euclidean between cluster means, as `dist(km$centers)`; PAM: between medoids with the clustering distance). `ValueError` for hierarchical clustering with Gower (no centre). |
| `distance_to_center()` | Series: distance of each row to its own cluster's centre or medoid (NaN for rows left out). |
| `cut(k)`, `memberships(ks=range(2, 7))` | Hierarchical only: labels for another k from the same tree, or one column per k (R's `cutree(h, k = 2:6)`). `ValueError` for other methods. |
| `write_up(language=None)` | A methods-and-results paragraph. |
| `plot(kind="clusters")` | `"clusters"` (first two principal components; principal coordinates for Gower), `"silhouette"`, `"profiles"` (cluster means in standard deviations, one line per cluster), `"dendrogram"` (hierarchical only), `"elbow"`, `"gap"`, `"criteria"` (when k was chosen automatically). Returns a matplotlib Figure. |

## `ChooseKResult`

| Attribute | Meaning |
|---|---|
| `table` | One row per k: `wss`, `avg_silhouette`, `calinski_harabasz`, `davies_bouldin`, `logW`, `E_logW`, `gap`, `gap_se` (k = 1 is included for the elbow and the gap statistic). |
| `best` | The k each criterion picks: `elbow`, `silhouette`, `gap`, `calinski_harabasz`, `davies_bouldin`. |
| `recommended` | The k with most votes within `k_range`; ties go to the higher average silhouette. |
| `votes` | k -> criteria that picked it. |
| `agree` | True when at least three criteria (or all, if fewer) pick `recommended`. |
| `method`, `k_range`, `gap_B`, `gap_method`, `space_h0`, `d_power`, `n`, `columns`, `standardized`, `metric`, `linkage`, `seed` | Settings used. |

Methods: `explain()`, `summary()`, `report()`, `checks()`, `to_markdown()`, `_repr_html_()`,
`plot(kind="elbow" | "gap" | "silhouette" | "criteria")`.

## Plot functions

`plot_elbow(res_or_fit, ax=None)`, `plot_gap(res_or_fit, ax=None)`, `plot_silhouette(fit, ax=None)`,
`plot_dendrogram(fit, ax=None, labels=True)`, `plot_clusters(fit, ax=None, labels=False)`, `plot_profiles(fit, ax=None)`. Each returns the
matplotlib Figure; matplotlib is imported only when you draw.

## Checks (`fit.checks()`)

| Key | Problem when |
|---|---|
| `cluster_scales` | The variables were not standardized and the largest standard deviation is 3 or more times the smallest (a plainmetrics rule of thumb). |
| `cluster_silhouette` | Average silhouette 0.25 or less (problem); 0.26-0.50 is reported as unclear (weak structure); Kaufman & Rousseeuw (1990). |
| `cluster_small` | A cluster has fewer than 5 rows or less than 5% of the sample. |
| `cluster_stability` | k-means only: the lowest adjusted Rand index across re-runs is below 0.65 (problem) or 0.65-0.90 (unclear); Steinley (2004). |
| `cluster_outliers` | Rows with a squared Mahalanobis distance above the chi-squared 0.999 quantile (Tabachnick & Fidell, 2013), for k-means and hierarchical clustering; for k-means the agreement (ARI) with PAM is added. Not a problem for PAM; skipped for the Gower distance. |
| `cluster_correlated` | A pair of clustering variables with \|r\| of 0.80 or more. |
| `cluster_mixed` | Text or category columns were left out (information when the Gower distance was used). |
| `cluster_inversions` | Centroid or median linkage gave a tree with reversals. |
| `cluster_missing` | More than 5% of rows were left out for missing values. |
| `cluster_k_agreement` | When k was chosen automatically: fewer than three criteria agree, or the gap statistic says k = 1. |
| `cluster_validation` | Never a problem: a reminder to validate by profiles and outside variables, not ANOVA on the clustering variables. |

`pm.advise(fit)` weighs these checks (family `"cluster"`) and returns one decision on the most pressing choice,
with the other issues listed under "Also note".

## Errors

| Error | When |
|---|---|
| `KeyError` | A name in `columns` is not in the data (the message lists the columns that exist). |
| `ValueError` | Fewer than 3 complete rows; `k` below 2 or not below the number of rows; `k` above the number of different rows (k-means); a selected column is text (use `metric="gower"`); a column has the same value in every row (cannot be standardized); infinite values; an unknown `algorithm`, `init`, `method`, `metric`, `gap_method`, `space_h0` or `standardize` value; Ward, centroid or median linkage with a non-Euclidean distance; `k-means` with a non-Euclidean distance in `choose_k`; an empty `k_range`; a plot kind that does not apply; more than 10,000 rows for PAM or hierarchical clustering (they keep every pairwise distance in memory; use k-means or a sample). |
| `TypeError` | `k` or `seed` is not a whole number; data with more than 2 dimensions. |

## Datasets

- `pm.datasets.load("usarrests")`: R's `USArrests` (50 states, 1973; McNeil, 1977).
- `pm.datasets.load("iris")`: Anderson's iris flowers (Fisher, 1936), 150 rows with the known species.
