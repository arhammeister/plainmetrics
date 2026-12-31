# INTEGRATION: cluster analysis (`plainmetrics.cluster`)

Worktree `/home/user/work/wt-cluster`, branch `wt/cluster`. New files only:

- `src/plainmetrics/cluster.py` (public API, reports, checks, advice, plots)
- `src/plainmetrics/_cluster_algo.py` (algorithms: distances, Gower, k-means, port of R's `hclust` Fortran and
  `cutree`, port of `cluster::pam` BUILD/SWAP, silhouette, Calinski-Harabasz, Davies-Bouldin, adjusted Rand,
  clusGap's W_k, `maxSE`, elbow)
- `tests/test_cluster.py`
- `src/plainmetrics/data/usarrests.csv` + `.txt`, `src/plainmetrics/data/iris.csv` + `.txt`
- `examples/cluster_example.py`
- `docs/how-to/cluster.md`, `docs/reference/cluster.md`, `docs/explanation/cluster.md`, `docs/id/cluster.md`

## 1. Public names to export from `plainmetrics/__init__.py`

```python
from . import cluster
from .cluster import ChooseKResult, ClusterResult, choose_k, hierarchical, kmeans, pam
```

Add to `__all__`:

```python
"cluster",
"kmeans",
"hierarchical",
"pam",
"choose_k",
"ClusterResult",
"ChooseKResult",
```

Importing the module is what registers the `"cluster"` advice family with `pm.advise()` (it calls
`register_advice` at import time), so the import line above is required, not optional. The plot functions stay in
the module (`pm.cluster.plot_elbow`, `plot_gap`, `plot_silhouette`, `plot_dendrogram`, `plot_clusters`,
`plot_profiles`) and are
also reached through `fit.plot(kind)`; no clash with the existing `pm.plot`.

## 2. CHANGELOG lines ("Unreleased", Added)

- Cluster analysis: `pm.kmeans()`, `pm.hierarchical()` and `pm.pam()` sort rows into groups and explain each
  cluster in plain English and Bahasa Indonesia ("Cluster 1 is high on Murder and low on UrbanPop"), with sizes,
  profiles, centres on both scales, silhouette widths, sums of squares, Calinski-Harabasz and Davies-Bouldin.
- k-means matches R's `kmeans(scale(x), k, nstart = 25)` (best of 25 starts with Hartigan's single-row moves,
  k-means++ or random starts, Lloyd option) and reports how often the starts agree and how stable the groups are
  across seeds (adjusted Rand index).
- Hierarchical clustering matches R's `hclust` and `cutree` exactly for all eight linkages (ward.D2, ward.D,
  complete, average, single, mcquitty, median, centroid), with the dendrogram, cophenetic correlation and
  agglomerative coefficient.
- PAM (k-medoids) matches `cluster::pam` (same medoids, objective and clusters), for outliers and any distance.
- `pm.choose_k()` compares the elbow, average silhouette, gap statistic (as `cluster::clusGap`, with all five
  `maxSE` rules), Calinski-Harabasz and Davies-Bouldin, recommends a k, and says why when they disagree; leave
  `k=None` to let any method choose.
- Mixed numeric and category data: the Gower distance (`metric="gower"`), matching `cluster::daisy`, for PAM and
  hierarchical clustering; other distances: Manhattan, maximum, correlation and Mahalanobis (for strongly
  correlated variables).
- Rescaling choices: z-scores (default), 0-1 by range (`standardize="range"`) or none.
- Cluster checks: unequal scales, silhouette strength (Kaufman & Rousseeuw bands), tiny clusters, stability,
  multivariate outliers, strongly correlated variables, category columns left out, reversals in the tree, rows lost
  to missing values, whether the k criteria agree, and a reminder to validate by profiles, not ANOVA.
- `fit.compare(data, columns)` validates clusters on outside variables (ANOVA with eta squared, Welch's ANOVA,
  Kruskal-Wallis; chi-squared with Cramer's V) and refuses the clustering variables themselves.
- `pm.advise(fit)` explains the choices of cluster analysis: which k, k-means or PAM or hierarchical, standardize
  or not, weak separation, very small clusters, overlapping variables, category columns.
- Plots: elbow, gap statistic, all k criteria, silhouette plot, dendrogram, cluster profiles ("snake plot"),
  and clusters on the first two principal components.
- `fit.center_distances()` and `fit.distance_to_center()` (distances between cluster centres and of each row to
  its own centre), and for hierarchical clustering `fit.cut(k)` / `fit.memberships(range(2, 7))` (labels for other
  k from the same tree, like R's `cutree(h, k = 2:6)`) and the agglomeration schedule (`fit.table("merges")`).
- `fit.predict(new_rows)` assigns new rows to the nearest centre or medoid; `fit.write_up()` gives a methods and
  results paragraph in both languages.
- Datasets: `usarrests` (R's USArrests) and `iris` (Anderson/Fisher).

## 3. mkdocs nav entries

```yaml
  - How-to recipes:
      - Cluster analysis: how-to/cluster.md
  - Reference:
      - Cluster analysis: reference/cluster.md
  - Explanation:
      - Understanding cluster analysis: explanation/cluster.md
  - Bahasa Indonesia:
      - Analisis klaster: id/cluster.md
```

All relative links in the four pages point to each other (`../how-to/cluster.md`, `../reference/cluster.md`,
`../explanation/cluster.md`, `../id/cluster.md`).

## 4. README

Row for the "What is included" table:

```markdown
| **Which cases group together? (cluster analysis)** | `kmeans(df, k)`, `hierarchical(df, k)`, `pam(df, k)`, `choose_k(df)` | k-means, Ward and other linkages, PAM (k-medoids), silhouette, gap statistic; matches R (new in 0.4.0) |
```

Bullet (if a feature list is used):

- **Cluster analysis** (new in 0.4.0): `pm.kmeans`, `pm.hierarchical`, `pm.pam` and `pm.choose_k` find
  segments, describe each one in plain words, check them (silhouette, stability, outliers, scales) and match R's
  `kmeans`, `hclust` and the `cluster` package.

Getting-started section text (English) for the shared page:

```markdown
## Cluster analysis: find groups in your data

Cluster analysis sorts cases (customers, firms, regions) into groups whose members are alike on the variables you
choose. There is no outcome variable: the groups come from the data.

    import plainmetrics as pm

    df = pm.datasets.load("usarrests").set_index("State")
    choice = pm.choose_k(df, range(2, 11), seed=2027)   # how many clusters? five criteria side by side
    print(choice.summary())

    fit = pm.kmeans(df, k=4, seed=2027)                 # or leave k out to let plainmetrics choose
    print(fit)                                          # sizes, profiles, separation and checks
    df["segment"] = fit.labels                          # the cluster of each state

Each cluster is described in plain words ("Cluster 1 is high on Murder and Assault and low on UrbanPop"). The
checks say whether the variables were put on the same scale, how clearly the clusters are separated (average
silhouette width), whether a cluster is tiny, whether the groups change with the random seed, and whether outliers
pull the centres. `pm.hierarchical(df, k=4)` draws the tree of joins (`fit.plot("dendrogram")`), and `pm.pam(df,
k=4)` uses real cases as centres, which resists outliers; with `metric="gower"` it handles category columns too.
Validate clusters by their profiles and on variables you did not cluster on (`fit.compare(df, ["sales"])`), never
by ANOVA on the clustering variables. `pm.advise(fit)` helps when the criteria disagree. For Bahasa Indonesia, call
`pm.set_options(language="id")`.
```

## 5. Wiring for shared files

- No change is needed in `advisor.py`, `models.py` or `_methods_core.py`: `pm.explain(fit)` and `pm.advise(fit)`
  work through `_pm_report()`, and the advice family registers itself on import (see section 1).
- At import time the module adds to shared lookup tables, without editing them:
  - `_advice_core.SOURCES` and `_advice_core.CITE` (`setdefault`) for: kaufman_rousseeuw, rousseeuw1987,
    tibshirani_gap, calinski_harabasz, davies_bouldin, hartigan_wong, arthur_kmeanspp, hubert_arabie, steinley_ari,
    milligan_cooper_k, milligan_cooper_std, gower1971, sokal_rohlf, murtagh_legendre, legendre_numerical,
    tabachnick_fidell, aldenderfer_blashfield, ketchen_shook, everitt_cluster, satopaa_kneedle, cohen1988.
    `CITE` entries are needed too, because `Decision.explain()` looks up `CITE[s]` for every source.
  - `_i18n.LABELS["id"]` (`setdefault`) for the names of the numbers shown in checks ("Angka: ..."): "SD ratio" ->
    "rasio SD", "average silhouette" -> "rata-rata silhouette", "smallest size" -> "ukuran terkecil", "lowest ARI"
    -> "ARI terendah", "outliers" -> "jumlah outlier", "largest |r|" -> "|r| terbesar", "rows left out" -> "baris
    yang ditinggalkan", "suggested k" -> "saran k", "chi-squared" -> "chi-square". The integrator may move these
    into `_i18n.py` and the `_register_labels()` call can then stay (it uses `setdefault`).
- Optional: add `"cluster": ("Cluster analysis", "Analisis klaster")` to `_advice_core.ISSUES`. Not required: the
  cluster `Decision` sets its own `title_msg` ("Cluster analysis: which number of clusters?" etc.).
- Optional, for `pm.suggest()` or `models.model_kind`: nothing needed.

## 6. Datasets added

| Name | Source | Licence |
|---|---|---|
| `usarrests` | R 4.3.3 `datasets::USArrests` (McNeil, 1977; World Almanac 1975 and Statistical Abstracts 1975), exported with `write.csv(data.frame(State = rownames(USArrests), USArrests))`. Kept exactly as in R, including Maryland's UrbanPop transcription error noted in `?USArrests`. | US government statistics, public domain |
| `iris` | R 4.3.3 `datasets::iris` (Anderson, 1935; Fisher, 1936), `write.csv(iris, row.names = FALSE)`; R's column names (`Sepal.Length`, ...). | Public domain |

If another worktree also ships `iris.csv`, keep one copy (both should be R's `iris`; this one has R's column names
and 150 rows).

## 7. Reference checks

Re-run three times (tests, a separate verification script, and the R comparison script) on 31 December 2026 with
R 4.3.3, cluster 2.1.6, factoextra 1.0.7. Cluster numbers are arbitrary in k-means, so k-means groups are compared
with the adjusted Rand index (1 = identical) and sizes sorted; hierarchical and PAM numbering is the same as R.

| What | Reference (R unless noted) | Ours | Reference value | Tolerance |
|---|---|---|---|---|
| k-means k=4 total within SS | `kmeans(scale(USArrests), 4, nstart=25)` | 56.4031734583 | 56.4031734583 | 1e-9 |
| k-means k=4 between SS / total SS | same | 139.596827 / 196.0 | 139.596827 / 196.0 | 1e-9 |
| k-means k=4 sizes (sorted) | same | [8, 13, 13, 16] | [8, 13, 13, 16] | exact |
| k-means k=4 groups | same | ARI = 1.000 | ARI = 1 | exact |
| k-means k=2: within SS; avg silhouette; CH | `set.seed(1); kmeans(x, k, nstart=50)`; `silhouette()`; CH formula | 102.862400; 0.408489; 43.4620 | 102.862400; 0.408489; 43.4620 | 1e-8 (k=8,9: ours lower SS = better optimum) |
| k-means k=3: within SS; avg silhouette; CH | `set.seed(1); kmeans(x, k, nstart=50)`; `silhouette()`; CH formula | 78.323269; 0.309431; 35.3076 | 78.323269; 0.309431; 35.3076 | 1e-8 (k=8,9: ours lower SS = better optimum) |
| k-means k=4: within SS; avg silhouette; CH | `set.seed(1); kmeans(x, k, nstart=50)`; `silhouette()`; CH formula | 56.403173; 0.339689; 37.9497 | 56.403173; 0.339689; 37.9497 | 1e-8 (k=8,9: ours lower SS = better optimum) |
| k-means k=5: within SS; avg silhouette; CH | `set.seed(1); kmeans(x, k, nstart=50)`; `silhouette()`; CH formula | 48.944203; 0.303078; 33.8013 | 48.944203; 0.303078; 33.8013 | 1e-8 (k=8,9: ours lower SS = better optimum) |
| k-means k=6: within SS; avg silhouette; CH | `set.seed(1); kmeans(x, k, nstart=50)`; `silhouette()`; CH formula | 42.833027; 0.285982; 31.4680 | 42.833027; 0.285982; 31.4680 | 1e-8 (k=8,9: ours lower SS = better optimum) |
| k-means k=7: within SS; avg silhouette; CH | `set.seed(1); kmeans(x, k, nstart=50)`; `silhouette()`; CH formula | 38.257643; 0.288969; 29.5493 | 38.257643; 0.288969; 29.5493 | 1e-8 (k=8,9: ours lower SS = better optimum) |
| k-means k=8: within SS; avg silhouette; CH | `set.seed(1); kmeans(x, k, nstart=50)`; `silhouette()`; CH formula | 33.777366; 0.267461; 28.8162 | 34.108651; 0.266540; 28.4781 | 1e-8 (k=8,9: ours lower SS = better optimum) |
| k-means k=9: within SS; avg silhouette; CH | `set.seed(1); kmeans(x, k, nstart=50)`; `silhouette()`; CH formula | 29.867886; 0.263755; 28.5064 | 30.092963; 0.261071; 28.2549 | 1e-8 (k=8,9: ours lower SS = better optimum) |
| k-means k=10: within SS; avg silhouette; CH | `set.seed(1); kmeans(x, k, nstart=50)`; `silhouette()`; CH formula | 26.183484; 0.262353; 28.8250 | 26.183484; 0.262353; 28.8250 | 1e-8 (k=8,9: ours lower SS = better optimum) |
| hclust ward.D2: 49 heights, merge, order, cutree(4), cophenetic r, ac | `hclust(dist(scale(USArrests)), "ward.D2")`, `cutree`, `cophenetic`, `coef.hclust` | max abs diff 4.4e-14; merge/order/cut4 equal; r=0.697527; ac=0.934621 | r=0.697527; ac=0.934621 | 1e-12 |
| hclust ward.D: 49 heights, merge, order, cutree(4), cophenetic r, ac | `hclust(dist(scale(USArrests)), "ward.D")`, `cutree`, `cophenetic`, `coef.hclust` | max abs diff 2.8e-14; merge/order/cut4 equal; r=0.684402; ac=0.974009 | r=0.684402; ac=0.974009 | 1e-12 |
| hclust complete: 49 heights, merge, order, cutree(4), cophenetic r, ac | `hclust(dist(scale(USArrests)), "complete")`, `cutree`, `cophenetic`, `coef.hclust` | max abs diff 4.9e-15; merge/order/cut4 equal; r=0.697944; ac=0.853158 | r=0.697944; ac=0.853158 | 1e-12 |
| hclust average: 49 heights, merge, order, cutree(4), cophenetic r, ac | `hclust(dist(scale(USArrests)), "average")`, `cutree`, `cophenetic`, `coef.hclust` | max abs diff 4.9e-15; merge/order/cut4 equal; r=0.718038; ac=0.737937 | r=0.718038; ac=0.737937 | 1e-12 |
| hclust single: 49 heights, merge, order, cutree(4), cophenetic r, ac | `hclust(dist(scale(USArrests)), "single")`, `cutree`, `cophenetic`, `coef.hclust` | max abs diff 4.9e-15; merge/order/cut4 equal; r=0.541272; ac=0.627613 | r=0.541272; ac=0.627613 | 1e-12 |
| hclust mcquitty: 49 heights, merge, order, cutree(4), cophenetic r, ac | `hclust(dist(scale(USArrests)), "mcquitty")`, `cutree`, `cophenetic`, `coef.hclust` | max abs diff 4.9e-15; merge/order/cut4 equal; r=0.621264; ac=0.791555 | r=0.621264; ac=0.791555 | 1e-12 |
| hclust median: 49 heights, merge, order, cutree(4), cophenetic r, ac | `hclust(dist(scale(USArrests)), "median")`, `cutree`, `cophenetic`, `coef.hclust` | max abs diff 4.4e-15; merge/order/cut4 equal; r=0.436442; ac=n/a (reversals) | r=0.436442; ac=NA | 1e-12 |
| hclust centroid: 49 heights, merge, order, cutree(4), cophenetic r, ac | `hclust(dist(scale(USArrests)), "centroid")`, `cutree`, `cophenetic`, `coef.hclust` | max abs diff 4.7e-15; merge/order/cut4 equal; r=0.607472; ac=n/a (reversals) | r=0.607472; ac=NA | 1e-12 |
| hclust average, Manhattan: heights, cutree(3) | `hclust(dist(x, "manhattan"), "average")` | max abs diff 5.3e-15 | - | 1e-12 |
| hclust complete, maximum: heights | `hclust(dist(x, "maximum"), "complete")` | max abs diff 4.7e-15 | - | 1e-12 |
| agnes ac (average; ward) | `agnes(x, method="average")$ac`; `agnes(x, method="ward")$ac` | 0.7379371455; 0.9346210235 | 0.7379371455; 0.9346210235 | 1e-12 |
| pam k=4: medoids; objective build/swap | `pam(scale(USArrests), 4)` | [1, 22, 36, 29]; 1.0351164314/1.0271019529 | [1, 22, 36, 29]; 1.0351164314/1.0271019529 | exact; 1e-12 |
| pam k=4: clustering; avg silhouette; per-cluster widths; 50 widths | `p$clustering`, `p$silinfo` | equal; 0.3389904388; max abs diff 5.0e-16; max abs diff 6.1e-16 | 0.3389904388 | 1e-12 |
| pam k=3 Manhattan: medoids; objective; clustering | `pam(dist(x, "manhattan"), 3)` | [31, 36, 15]; 2.0061257336 | [31, 36, 15]; 2.0061257336 | exact; 1e-12 |
| pam k=3 unscaled: medoids; objective | `pam(USArrests, 3)` | [22, 25, 27]; 29.31018613 | [22, 25, 27]; 29.31018613 | exact; 1e-10 |
| silhouette of R's k-means: 50 widths, neighbours, average | `silhouette(km$cluster, dist(x))` | max abs diff 5.6e-16; neighbours equal; 0.3396889143 | 0.3396889143 | 1e-12 |
| silhouette of Ward k=4: 50 widths, average | `silhouette(cutree(hclust(d,"ward.D2"),4), d)` | max abs diff 6.1e-16; 0.3370187184 | 0.3370187184 | 1e-12 |
| maxSE: 5 rules on R's gap table | `maxSE(gap, SE.sim, method)` | [3, 2, 4, 3, 4] | [3, 2, 4, 3, 4] | exact |
| clusGap (pam, scaledPCA, B=100): logW k=1..8; E.logW; SE.sim | `clusGap(x, pam, K.max=8, B=100)` | logW max abs diff 5.3e-15; E.logW max abs z = 0.68; SE max abs diff 8.5e-03 | random reference data | logW 1e-12; E.logW within 4 SE; SE within 0.02 |
| clusGap (pam, original, B=100): logW; E.logW | `clusGap(x, pam, K.max=6, B=100, spaceH0="original")` | logW max abs diff 4.0e-15; E.logW max abs z = 0.69 | random | 1e-12; 4 SE |
| clusGap (kmeans): logW k=1-5,7 | `set.seed(42); clusGap(x, kmeans, nstart=25, K.max=8)` | max abs diff 4.9e-15 | k=6,8: R stopped at a worse k-means optimum | 1e-10 |
| factoextra silhouette curve, pam k=2..10 | `fviz_nbclust(x, pam, method="silhouette")` | max abs diff 5.6e-16 | - | 1e-12 |
| factoextra silhouette and WSS curves, hcut k=1..10 | `fviz_nbclust(x, hcut, method="silhouette"/"wss")` | max abs diff 3.9e-16; max abs diff 4.7e-13 | - | 1e-12; 1e-9 |
| factoextra hcut k=4: clusters, sizes | `hcut(x, k=4, hc_method="ward.D2", stand=FALSE)` | equal; [7, 12, 19, 12] | [7, 12, 19, 12] | exact |
| iris k-means k=3: within SS, sizes | `kmeans(scale(iris[,1:4]), 3, nstart=25)` | 138.8883597174; [47, 50, 53] | 138.8883597174; [47, 50, 53] | 1e-9 |
| iris pam k=3: medoids, objective, avg silhouette | `pam(scale(iris[,1:4]), 3)` | [8, 113, 56]; 0.8757051297; 0.4566431523 | [8, 113, 56]; 0.8757051297; 0.4566431523 | 1e-12 |
| iris Ward: 149 heights, cutree(3), cophenetic r, ac | `hclust(dist(scale(iris[,1:4])), "ward.D2")` | max abs diff 4.6e-14; r=0.8226303613; ac=0.9867557738 | r=0.8226303613; ac=0.9867557738 | 1e-12 |
| Gower distance, flower (binary, nominal, ordinal, numeric): 153 pairs | `daisy(flower, metric="gower")` | max abs diff 5.6e-16 | - | 1e-12 |
| Gower distance, iris subset with species and ordered size: 435 pairs | `daisy(ir[...], metric="gower")` | max abs diff 1.1e-16 | - | 1e-12 |
| pam on Gower, k=3: medoids, objective, clustering | `pam(daisy(...), 3)` | [8, 15, 25]; 0.1023437500; equal | [8, 15, 25]; 0.1023437500 | exact; 1e-12 |
| hclust average on Gower: heights, cutree(3) | `hclust(daisy(...), "average")` | max abs diff 4.2e-16; equal | - | 1e-12 |
| compare(): ANOVA F, eta squared; Welch F, df2; Kruskal H | `aov`, `oneway.test`, `kruskal.test` on iris clusters | 527.425326, 0.87768863; 842.379885, 70.427666; 126.431464 | 527.425326, 0.87768863; 842.379885, 70.427666; 126.431464 | rel 1e-10 |
| compare(): chi-squared (3x3; 2x2 with Yates) | `chisq.test(table(cl, Species))` | 187.635488; 35.283750 | 187.635488; 35.283750 | rel 1e-10 |
| adjusted Rand index (R k-means vs R pam) | scikit-learn `adjusted_rand_score` (reference env only) | 0.767941215830 | 0.767941215830 | 1e-12 |
| Mahalanobis distances (3 pairs), pam k=4 and average-linkage tree on them | `sqrt(mahalanobis(x, x[i,], cov(x)))`; `pam(as.dist(M), 4)`; `hclust(as.dist(M), "average")` | 4.396944, 1.545052, 3.166424; medoids [1, 6, 36, 41], objective, clustering, 49 heights, cutree(4) equal | same | 1e-12 |
| Distances between k-means centres (6 pairs); distance of each row to its centre (50) | `dist(km$centers)`; `sqrt(rowSums((x - km$centers[km$cluster,])^2))` | 1.874055, 2.117941, 2.411241, 2.684572, 3.246984, 3.887882; 50 values max abs diff < 1e-12 | same | 1e-12 |
| Memberships for k = 2..6 from the Ward tree | `cutree(hclust(d, "ward.D2"), k = 2:6)` | 50 x 5 labels equal | same | exact |
| Davies-Bouldin (R k-means labels) | scikit-learn `davies_bouldin_score` | 0.996966841009 | 0.996966841009 | 1e-12 |


## 8. Gaps

- k-means `algorithm="hartigan-wong"` is Lloyd's rounds plus Hartigan's single-row transfers until none helps
  (the same stopping rule as R's Hartigan-Wong, AS 136), not a line-by-line port of the AS 136 Fortran. Results
  match R's best solutions (total within SS to 1e-9 for k = 2-7 and 10 on USArrests, k = 3 on iris); at k = 8 and
  9 our search found lower within SS than R's `nstart = 50`. R's `"MacQueen"` variant is not offered.
- The gap statistic uses random reference data, so `E_logW`, `gap` and `gap_se` can only be compared with
  `clusGap` within simulation error (done: all within 0.7 combined SE); `logW` and the `maxSE` rules match
  exactly. With `method="kmeans"`, R's own clusGap run stopped at a worse k-means optimum for k = 6 and 8, so
  logW there differs (ours is the lower, better value).
- Bootstrap stability of each cluster (Hennig's `fpc::clusterboot`, Jaccard) is not included: `fpc` is not
  installed here, so it could not be checked against R. Stability is covered by re-runs with other seeds (ARI).
- Not included (not requested, would need their own references): divisive clustering (`cluster::diana`), fuzzy
  clustering (`fanny`), model-based clustering (`mclust`), SPSS TwoStep and DBSCAN. k-means itself stays
  Euclidean (as in R); the Mahalanobis distance is offered for PAM and hierarchical clustering.
- The "high/low" wording in cluster descriptions uses half a standard deviation from the overall mean; this is a
  plainmetrics convention (stated as such in the output and docs), not a published cut-off. The unequal-scales
  rule (largest SD 3 or more times the smallest) and the correlated-variables rule (|r| of 0.80 or more) are also
  labelled as rules of thumb. The cophenetic correlation is reported without a pass/fail threshold, because no
  well-sourced cut-off exists.
- For k-means on more than 5,000 rows, silhouette widths are computed on a random sample of 5,000 rows (stated in
  the report), because they need all pairwise distances. PAM and hierarchical clustering need an n x n distance
  matrix, so they refuse more than 10,000 rows with a message that suggests k-means or a random sample.
- `predict()` for hierarchical clustering uses the nearest cluster centroid (hierarchical clustering has no rule
  for new rows; documented), and is refused for hierarchical clustering with the Gower distance.
- `mkdocs build --strict` could not be run here (mkdocs is not installed in the environment); every relative link
  in the four pages was checked by hand to point to an existing page.
- The brief's coverage command with `--cov=plainmetrics.cluster` fails in this environment with
  "cannot load module more than once per process" (a numpy/coverage import-order issue unrelated to this module);
  `--cov=plainmetrics` works and was used for the numbers below.

## 9. Tests, coverage, lint

- `tests/test_cluster.py`: 86 tests, about 10 seconds.
- Coverage (`PYTHONPATH=$PWD/src python -m pytest tests/test_cluster.py --cov=plainmetrics`):
  `cluster.py` 99% (1347 statements, 10 missed), `_cluster_algo.py` 99% (475 statements, 1 missed).
- `ruff check src tests examples`, `ruff format --check src tests examples`, `mypy` (project config) and
  `mypy --disallow-untyped-defs --disallow-incomplete-defs src/plainmetrics/cluster.py
  src/plainmetrics/_cluster_algo.py`: all pass.
- Full suite `PYTHONPATH=$PWD/src /tmp/pmenv414/bin/python -m pytest -q`: 289 passed (the 2 warnings come from existing tests; `tests/test_cluster.py` passes with `-W error`).
- The module imports without matplotlib (plots import it lazily) and plot tests use
  `pytest.importorskip("matplotlib")`; only numpy/scipy/pandas APIs available in numpy<2.3, scipy<1.16, pandas<3
  are used; Python 3.10 syntax.
