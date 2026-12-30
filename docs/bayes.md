# Bayesian models

```python
pm.explain(idata, hdi_prob=0.94, rope=None, var_names=None)
pm.bayes.diagnose(idata)
```

plainmetrics reads the posterior samples of any Bayesian model, for example
from PyMC (`pm.sample()`) or Bambi (`model.fit()`), as an ArviZ
`InferenceData` (ArviZ 0.x) or `DataTree` (ArviZ 1.x). It does not fit the
model; your Bayesian library does that.

```bash
pip install "plainmetrics[bayes]"   # adds ArviZ, needed only for PSIS-LOO
```

## What each parameter gets

- the posterior mean ("most likely around")
- the highest density interval: "there is a 94% probability it lies
  between ..."
- the probability of direction: how sure we can be that it is positive
  (or negative)
- with `rope=(-0.1, 0.1)`, the probability that the effect is too small to
  matter (Kruschke, 2018). Give a dict to use a different range per
  parameter.

## The checks

| Check | Function | Rule used |
|---|---|---|
| Did the chains agree? | `bayes.rhat(idata)` | rank-normalised split R-hat at or below 1.01 (Vehtari et al., 2021) |
| Enough independent draws? | `bayes.ess(idata)` | bulk and tail ESS of at least 100 per chain |
| Did the sampler hit trouble? | `bayes.divergences(idata)` | no divergent transitions |
| Could the sampler move freely? | `bayes.energy(idata)` | E-BFMI above 0.3 in every chain |
| Was sampling efficient? | `bayes.tree_depth(idata)` | under 1% of draws at the maximum tree depth |
| Does simulated data look like yours? | `bayes.ppc(idata)` | posterior predictive p-values for mean, spread and zeros between 0.025 and 0.975 |
| How well would it predict new data? | `bayes.loo(idata)` | PSIS-LOO with every Pareto k at or below 0.7 |

Checks whose information is missing (for example no posterior predictive
samples) are skipped, with a note on how to add it.

## How the numbers are computed

R-hat, effective sample size, E-BFMI and the HDI are computed with NumPy,
following Vehtari et al. (2021) and the Stan reference manual. The test
suite checks them against ArviZ to many decimal places. This keeps the
results the same across ArviZ versions. Note that ArviZ 1.x computes tail
ESS at its own default interval (89%); plainmetrics uses the 5% and 95%
quantiles of the original paper.
