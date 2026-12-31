# Understanding cluster analysis

Cluster analysis sorts cases (people, firms, regions) into groups whose members are alike on the variables you
chose. Unlike regression there is no outcome variable: the groups are found from the data. A marketing student
might cluster customers on how often they buy, how much they spend and how price-sensitive they are, and then
describe each segment. Recipes are in the [how-to page](../how-to/cluster.md) and every argument is in the
[reference](../reference/cluster.md).

## Three ways to form clusters

**k-means** places k centres, puts each row with its nearest centre, moves each centre to the mean of its rows,
and repeats until nothing changes. It makes the total *within-cluster sum of squares* (the squared distance of
every row to its centre, added up) as small as it can. Because the result depends on where the centres start,
many random starts are tried and the best is kept (`n_init=25`, like `nstart = 25` in R). plainmetrics finishes
each start with Hartigan's single-row moves (Hartigan & Wong, 1979): a row moves to another cluster whenever that
lowers the total, which is the stopping rule of R's default algorithm.

**Hierarchical (agglomerative) clustering** starts with every row as its own group and joins the two closest
groups, step by step, until one group is left. The joins form a tree, the *dendrogram*; cutting it at a height
gives the clusters. The *linkage* says how close two groups are: Ward's method (`ward.D2`) joins the pair that
adds the least within-group variation, so it makes compact clusters (Murtagh & Legendre, 2014); `complete` uses
the farthest pair of rows, `average` the average of all pairs, and `single` the closest pair (which tends to form
long chains). Centroid and median linkage can join groups lower than an earlier join (a *reversal*), which makes
the tree hard to read (Legendre & Legendre, 2012).

**PAM (partitioning around medoids, or k-medoids)** works like k-means, but each cluster is represented by a
real row, its *medoid*: the case with the smallest total distance to the others in its cluster. It adds up plain
distances, not squared ones, so a few extreme rows pull much less (Kaufman & Rousseeuw, 1990). It also works
with any distance, including the Gower distance for mixed data.

## Before clustering: scales, overlap and categories

**Standardize when the units differ.** Distances add up differences on every variable. Income in rupiah would
swamp a 1-5 rating, so the clusters would only reflect income. Turning each variable into z-scores (minus the
mean, divided by the standard deviation) makes them count equally (Milligan & Cooper, 1988). That is the
default. Milligan and Cooper found that dividing by the range recovered clusters even better in their
simulations; use `standardize="range"` for that.

**Overlapping variables count twice.** If two variables measure nearly the same thing (|r| of 0.80 or more), what
they share gets double weight (Hair et al., 2019). Keep one, average them, cluster on principal component
scores, or use the Mahalanobis distance (`metric="mahalanobis"` with PAM or hierarchical clustering), which
measures distance after taking out the correlations between the variables.

**Categories need their own distance.** Coding regions as 1, 2, 3 and running k-means pretends that region 3 is
"more" than region 1. The Gower distance (Gower, 1971) handles mixed data: numeric columns count by their
difference divided by the range, categories count 0 when equal and 1 when different, ordered categories count
by their rank, and the result is the average over the columns. plainmetrics matches R's
`cluster::daisy(x, metric = "gower")`.

**Outliers.** A row far from all others (squared Mahalanobis distance beyond the chi-squared cut-off at
p < .001; Tabachnick & Fidell, 2013) can pull a k-means centre or form a cluster of its own. Check it for data
errors, and compare with PAM.

## How many clusters?

There is no single right k. Five criteria each look at a different side of a good solution (Milligan & Cooper,
1985, compared many of them):

- **Elbow.** The within-cluster sum of squares always falls as k grows; the elbow is where adding a cluster stops
  helping much. plainmetrics takes the point farthest below the straight line joining the ends of the curve, with
  both axes scaled to 0-1 (the idea of Satopaa et al., 2011). The elbow is a visual aid and depends on the range
  of k you try.
- **Average silhouette width** (Rousseeuw, 1987). For each row, *a* is its average distance to the other rows of
  its cluster and *b* its average distance to the rows of the nearest other cluster. Its silhouette width is
  (b - a) / max(a, b): near 1 it clearly belongs to its cluster, near 0 it sits on a border, below 0 it is closer
  to another cluster. The k with the highest average is picked.
- **Gap statistic** (Tibshirani et al., 2001). It compares the within-cluster spread with what you would get in
  random data with no clusters, drawn uniformly in a box around the data (along the principal components by
  default, as R's `clusGap`). The gap is how much tighter the real clusters are. The `firstSEmax` rule takes the
  first local maximum of the gap and then the smallest k whose gap is within one simulation standard error of it.
  The gap statistic can say k = 1: no more structure than random data. The reference data are random, so the gap
  moves a little from run to run (set `seed`).
- **Calinski-Harabasz index** (Calinski & Harabasz, 1974): between-cluster spread divided by within-cluster
  spread, each per degree of freedom. Higher is better.
- **Davies-Bouldin index** (Davies & Bouldin, 1979): for each cluster, the worst ratio of (its spread + another
  cluster's spread) to the distance between their centres, averaged. Lower is better. It often keeps falling as k
  grows, so a pick at the top of the range should be read with care.

plainmetrics suggests the k picked by most criteria (ties go to the higher average silhouette) and flags the
choice when fewer than three agree. In the end, choose a k whose clusters you can describe, name and use, and
say which criteria supported it (Hair et al., 2019).

## Reading the result

**Profiles.** Each cluster is described by the mean of every variable, compared with the overall mean in
standard-deviation units (z). plainmetrics calls a cluster "high" or "low" on a variable when its mean is at
least half a standard deviation above or below the overall mean (a plainmetrics convention for plain-language
descriptions, not a published cut-off).

**Average silhouette width**, read with the bands of Kaufman and Rousseeuw (1990):

| Average silhouette | Reading |
|---|---|
| above 0.70 | strong structure |
| 0.51 - 0.70 | reasonable structure |
| 0.26 - 0.50 | weak structure that could be artificial; check with other methods |
| 0.25 or less | no substantial structure |

Survey data often land in the weak band. That does not forbid clustering, but describe the clusters as
tendencies, not sharp types.

**Between / total sum of squares.** The share of the variation that lies between clusters, like R-squared. It
always grows with k, so use it to compare solutions with the same k.

**Cophenetic correlation** (hierarchical; Sokal & Rohlf, 1962): the correlation between the original distances and
the heights at which pairs of rows are joined in the tree. Closer to 1 means the tree keeps the distances well.

**Agglomerative coefficient** (hierarchical; Kaufman & Rousseeuw, 1990): for each row, the height of its first join
divided by the height of the final join; the coefficient is 1 minus the average. Near 1 means a clear group
structure. It grows with the number of rows, so compare it only between trees of the same data.

**Stability.** k-means depends on random starts. plainmetrics refits with other seeds and compares the labellings
with the *adjusted Rand index* (ARI; Hubert & Arabie, 1985): 1 for identical groups, about 0 for chance agreement.
Steinley (2004) reads 0.90 or more as excellent, 0.80 good, 0.65 moderate and below 0.65 poor.

## Validating clusters: profiles, not p-values

Do not run ANOVA or t-tests on the variables you clustered on to "prove" that the clusters differ. The method
built the clusters to differ on exactly those variables, so the p-values come out tiny even for random data
(Aldenderfer & Blashfield, 1984; Hair et al., 2019). Instead:

1. Name each cluster from its profile; a cluster you cannot describe is not a finding.
2. Check that the clusters come back with another method (k-means vs PAM vs Ward), another seed, or half of the
   sample (the adjusted Rand index measures agreement).
3. Compare the clusters on outside variables that were not used to form them and that theory links to the
   segments, such as sales, satisfaction or region (Ketchen & Shook, 1996). Here p-values are fair:
   `fit.compare(data, ["sales"])` gives ANOVA with eta squared (Cohen's 1988 guide: .01 small, .06 medium,
   .14 large), Welch's ANOVA and Kruskal-Wallis for numbers, and the chi-squared test with Cramer's V (.1 small,
   .3 medium, .5 large) for categories.

## How plainmetrics matches R

| Quantity | R function | Match |
|---|---|---|
| k-means total within SS, sizes, groups | `kmeans(scale(x), k, nstart = 25)` | same best solution (to 1e-9); cluster numbers can differ |
| Merge order, heights, leaf order, groups | `hclust(dist(x), method)`, `cutree()` | identical (all eight linkages, to 1e-12) |
| Cophenetic correlation, agglomerative coefficient | `cor(cophenetic(h), d)`, `cluster::coef.hclust`, `agnes()$ac` | to 1e-12 |
| Medoids, objective, clustering | `cluster::pam()` | identical |
| Silhouette widths and neighbours | `cluster::silhouette()` | to 1e-12 |
| Gap statistic | `cluster::clusGap()`, `maxSE()` | log W_k exact; E[log W_k] within simulation error; maxSE rules identical |
| Gower distance | `cluster::daisy(metric = "gower")` | to 1e-12 |

## References

- Aldenderfer, M. S., & Blashfield, R. K. (1984). *Cluster Analysis*. Sage.
- Arthur, D., & Vassilvitskii, S. (2007). k-means++: The advantages of careful seeding. *Proceedings of the 18th
  Annual ACM-SIAM Symposium on Discrete Algorithms*, 1027-1035.
- Calinski, T., & Harabasz, J. (1974). A dendrite method for cluster analysis. *Communications in Statistics, 3*(1),
  1-27.
- Cohen, J. (1988). *Statistical Power Analysis for the Behavioral Sciences* (2nd ed.). Erlbaum.
- Davies, D. L., & Bouldin, D. W. (1979). A cluster separation measure. *IEEE Transactions on Pattern Analysis and
  Machine Intelligence, PAMI-1*(2), 224-227.
- Everitt, B. S., Landau, S., Leese, M., & Stahl, D. (2011). *Cluster Analysis* (5th ed.). Wiley.
- Gower, J. C. (1971). A general coefficient of similarity and some of its properties. *Biometrics, 27*(4), 857-871.
- Hair, J. F., Black, W. C., Babin, B. J., & Anderson, R. E. (2019). *Multivariate Data Analysis* (8th ed.).
  Cengage.
- Hartigan, J. A., & Wong, M. A. (1979). Algorithm AS 136: A k-means clustering algorithm. *Journal of the Royal
  Statistical Society: Series C, 28*(1), 100-108.
- Hubert, L., & Arabie, P. (1985). Comparing partitions. *Journal of Classification, 2*(1), 193-218.
- Kaufman, L., & Rousseeuw, P. J. (1990). *Finding Groups in Data: An Introduction to Cluster Analysis*. Wiley.
- Ketchen, D. J., & Shook, C. L. (1996). The application of cluster analysis in strategic management research: An
  analysis and critique. *Strategic Management Journal, 17*(6), 441-458.
- Legendre, P., & Legendre, L. (2012). *Numerical Ecology* (3rd English ed.). Elsevier.
- Milligan, G. W., & Cooper, M. C. (1985). An examination of procedures for determining the number of clusters in a
  data set. *Psychometrika, 50*(2), 159-179.
- Milligan, G. W., & Cooper, M. C. (1988). A study of standardization of variables in cluster analysis. *Journal of
  Classification, 5*(2), 181-204.
- Murtagh, F., & Legendre, P. (2014). Ward's hierarchical agglomerative clustering method: Which algorithms
  implement Ward's criterion? *Journal of Classification, 31*(3), 274-295.
- Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis.
  *Journal of Computational and Applied Mathematics, 20*, 53-65.
- Satopaa, V., Albrecht, J., Irwin, D., & Raghavan, B. (2011). Finding a "kneedle" in a haystack: Detecting knee
  points in system behavior. *31st International Conference on Distributed Computing Systems Workshops*, 166-171.
- Sokal, R. R., & Rohlf, F. J. (1962). The comparison of dendrograms by objective methods. *Taxon, 11*(2), 33-40.
- Steinley, D. (2004). Properties of the Hubert-Arabie adjusted Rand index. *Psychological Methods, 9*(3), 386-396.
- Tabachnick, B. G., & Fidell, L. S. (2013). *Using Multivariate Statistics* (6th ed.). Pearson.
- Tibshirani, R., Walther, G., & Hastie, T. (2001). Estimating the number of clusters in a data set via the gap
  statistic. *Journal of the Royal Statistical Society: Series B, 63*(2), 411-423.
