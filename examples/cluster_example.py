"""Cluster analysis with plainmetrics: which US states are alike on violent crime?

Run it with:  python examples/cluster_example.py
"""

import plainmetrics as pm
from plainmetrics import cluster

# 50 US states (1973): arrests per 100,000 residents and the share of people in cities.
df = pm.datasets.load("usarrests").set_index("State")

# 1. How many clusters? Five criteria side by side, with a suggestion.
choice = cluster.choose_k(df, range(2, 9), method="kmeans", seed=2027, gap_B=50)
print(choice.summary())

# 2. k-means with the suggested k (standardized variables, 25 random starts, like R's kmeans(..., nstart = 25)).
fit = cluster.kmeans(df, k=4, seed=2027)
print(fit)  # profiles, silhouette, checks
print(fit.labels.head())  # the cluster of every state

# 3. The same in Bahasa Indonesia, and a paragraph for the methods/results section.
print(fit.summary(language="id"))
print(fit.write_up())

# 4. Compare with PAM (k-medoids) and Ward's hierarchical clustering.
medoids = cluster.pam(df, k=4)
print(medoids.medoids)
tree = cluster.hierarchical(df, k=4, method="ward.D2")
print(tree.details["cophenetic_correlation"], tree.details["agglomerative_coefficient"])

# 5. What should I do about the checks? The decision advisor weighs them.
print(pm.advise(fit))

# 6. Assign new rows to the nearest cluster.
print(fit.predict(df.head(3)))
