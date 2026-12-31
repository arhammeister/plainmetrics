# How to run a cluster analysis

Recipes for `pm.kmeans()`, `pm.hierarchical()`, `pm.pam()` and `pm.choose_k()`. Each one is a few lines you
can copy. For every argument and attribute see the [reference](../reference/cluster.md); for what the numbers
mean and where the thresholds come from see the [explanation](../explanation/cluster.md). Bahasa Indonesia:
[tutorial analisis klaster](../id/cluster.md).

All examples use the shipped data set of the 50 US states (arrests per 100,000 residents in 1973):

```python
import plainmetrics as pm

df = pm.datasets.load("usarrests").set_index("State")  # the state names become the row labels
```

## Find segments with k-means

```python
fit = pm.kmeans(df, k=4, seed=2027)
print(fit)  # what was done, cluster sizes, profiles, separation, and every check
```

By default every numeric column is used, the variables are standardized to z-scores first (like R's
`scale()`), and the best of 25 random starts is kept (like `kmeans(..., nstart = 25)` in R). Set `seed` so you
get the same clusters again; when you leave it out a seed is drawn and saved in `fit.details["seed"]`.

## Let plainmetrics choose the number of clusters

```python
fit = pm.kmeans(df, seed=2027)  # k=None: chosen with five criteria
print(fit.choose_k)  # elbow, silhouette, gap statistic, Calinski-Harabasz, Davies-Bouldin
```

Or look at the criteria first and pick k yourself:

```python
choice = pm.choose_k(df, range(2, 11), method="kmeans", seed=2027)
print(choice.summary())
choice.table  # every number, one row per k
choice.recommended  # the k most criteria agree on
choice.plot("criteria")  # all curves side by side
```

The gap statistic uses random reference data (`gap_B=100` sets, as R's `cluster::clusGap`); use a smaller
`gap_B` for a quick look, or `gap_B=0` to skip it.

## Choose the variables

```python
fit = pm.kmeans(df, k=3, columns=["Murder", "Assault", "Rape"], seed=1)
```

To rescale each variable to 0-1 by its range instead of z-scores (Milligan & Cooper, 1988), use
`standardize="range"`; to keep the original units (for example all items on the same 1-5 scale), use
`standardize=False`.

Text columns are never turned into numbers; they are left out and named in a check. For mixed numeric and
category columns use the Gower distance (below).

## Read the clusters

```python
fit.labels  # cluster of each row (1..k), on your data's index; rows with missing values are <NA>
fit.sizes  # rows per cluster
fit.profiles  # mean of each variable per cluster, the overall mean, and z-scores (z_Cluster 1, ...)
fit.descriptions  # one sentence per cluster, in English and Bahasa Indonesia
fit.centers  # cluster means on the original scale (PAM: the medoid rows)
fit.centers_std  # the same in z-scores
fit.silhouette  # silhouette width and next-best cluster of every row
fit.silhouette_clusters  # average silhouette width per cluster
fit.avg_silhouette, fit.between_ratio, fit.calinski_harabasz, fit.davies_bouldin
fit.center_distances()  # how far apart the cluster centres are (close clusters are hard to tell apart)
fit.distance_to_center()  # how far each row is from its own centre (large = fits its cluster poorly)
```

Save the labels with your data:

```python
df["segment"] = fit.labels
```

## Hierarchical clustering (Ward's method) and the dendrogram

```python
tree = pm.hierarchical(df, k=4, method="ward.D2")
tree.plot("dendrogram")
tree.details["cophenetic_correlation"], tree.details["agglomerative_coefficient"]
tree.memberships(range(2, 7))  # labels for k = 2..6 from the same tree, like R's cutree(h, k = 2:6)
tree.table("merges")  # the agglomeration schedule: which groups joined at which height
```

Other linkages: `"complete"`, `"average"`, `"single"`, `"mcquitty"`, `"median"`, `"centroid"` and `"ward.D"`
(R's names). Other distances: `metric="manhattan"`, `"maximum"`, `"correlation"`, `"mahalanobis"` or `"gower"`
(Ward, centroid and median linkage need the Euclidean distance).

## Strongly correlated variables

If two clustering variables measure nearly the same thing, keep one, average them, or use the Mahalanobis
distance, which takes out what they share:

```python
pm.pam(df, k=4, metric="mahalanobis")
pm.hierarchical(df, k=4, method="average", metric="mahalanobis")
```

## PAM (k-medoids) when there are outliers

```python
med = pm.pam(df, k=4)
print(med.medoids)  # the real rows that represent each cluster
```

PAM uses real rows as centres and unsquared distances, so a few extreme rows pull much less than in k-means.

## Mixed numeric and category columns (Gower distance)

```python
customers = ...  # a DataFrame with numbers and categories (gender, region, product type)
seg = pm.pam(customers, k=3, metric="gower")
# or: pm.hierarchical(customers, k=3, metric="gower", method="average")
```

Numeric columns count by their difference divided by the range, categories count 0 when equal and 1 when
different, and ordered categories (`pd.Categorical(..., ordered=True)`) count by their rank, as in R's
`cluster::daisy(x, metric = "gower")`.

## Check that the clusters mean something

The checks in `print(fit)` cover standardization, silhouette strength, tiny clusters, stability across seeds,
outliers, correlated variables, category columns and missing rows. Then validate the clusters on variables that
were **not** used to form them:

```python
data = pm.datasets.load("iris")
fit = pm.kmeans(data, k=3, seed=1)  # clusters on the four measurements
print(fit.compare(data, ["Species"]))  # chi-squared test and Cramer's V
```

`compare()` refuses the clustering variables themselves: an ANOVA on them is circular, because the clusters
were built to differ on them.

## Get advice when the checks disagree

```python
print(pm.advise(fit))
```

The advisor explains the choice in front of you (which k, k-means or PAM, standardize or not, what to do with
weak separation, overlapping variables or category columns) with options A, B, C and sources.

## Plots

```python
fit.plot("clusters")  # rows on the first two principal components, coloured by cluster
fit.plot("silhouette")  # silhouette plot
fit.plot("profiles")  # each cluster's means in standard deviations (a "snake plot")
tree.plot("dendrogram")  # hierarchical only
choice.plot("elbow"); choice.plot("gap"); choice.plot("silhouette")
```

Each returns a matplotlib Figure (`fig.savefig("clusters.png", dpi=200)`).

## Assign new rows to the clusters

```python
fit.predict(new_rows)  # nearest centre (k-means), nearest medoid (PAM)
```

## Write it up

```python
print(fit.write_up())  # English
print(fit.write_up(language="id"))  # Bahasa Indonesia
```

## Match R exactly

| R | plainmetrics |
|---|---|
| `kmeans(scale(x), 4, nstart = 25)` | `pm.kmeans(x, 4, n_init=25)` (same within SS; cluster numbers may differ) |
| `hclust(dist(scale(x)), "ward.D2"); cutree(h, 4)` | `pm.hierarchical(x, 4, method="ward.D2")` (same merges, heights and groups) |
| `cluster::pam(scale(x), 4)` | `pm.pam(x, 4)` (same medoids, objective and clustering) |
| `cluster::silhouette(cl, dist(scale(x)))` | `fit.silhouette` |
| `cluster::clusGap(scale(x), pam, K.max = 8, B = 100)` | `pm.choose_k(x, range(2, 9), method="pam", gap_B=100)` |
| `cluster::daisy(x, metric = "gower")` + `pam` | `pm.pam(x, k, metric="gower")` |
