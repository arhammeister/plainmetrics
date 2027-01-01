# Reference: loss models and risk theory

Six functions in two modules. Every one returns a result with `.summary()`, `.explain()`,
`.explain(language="id")`, `.to_dict()`, `.to_markdown()`, `.tables`, `.values` and `.plot()`.
The numbers are checked against R 4.3.3 (actuar 3.3-4, MASS 7.3-60) in `tests/test_loss_models.py`
and `tests/test_risk_theory.py`; the R scripts are in `tests/reference/`.

Distributions (names used everywhere below, with their parameters):

| name | parameters | R (actuar / stats) |
| --- | --- | --- |
| `"exponential"` | `scale` (the mean) | `dexp(rate = 1/scale)` |
| `"gamma"` | `shape`, `scale` | `dgamma(shape, scale = scale)` |
| `"lognormal"` | `meanlog`, `sdlog` | `dlnorm` |
| `"weibull"` | `shape`, `scale` | `dweibull` |
| `"pareto"` | `shape`, `scale` | `actuar::dpareto` (Pareto II / Lomax) |
| `"loglogistic"` | `shape`, `scale` | `actuar::dllogis` |

`risk_measures` also takes `"normal"` with `mean` and `sd`.

## `plainmetrics.loss_models`

### `fit_losses(losses, dists=(...all six...), *, truncation=None, censoring=None, column=None, counts=None)`

Maximum likelihood fit of each distribution; the best has the lowest AIC.

- `losses`: list, array, Series, or a DataFrame with `column=`. With `counts=`, the group boundaries.
- `truncation`: a deductible (one number, or one per loss); losses at or below it were never reported.
- `censoring`: a policy limit (a number), True/False flags per loss, or the name of a flag column.
- `counts`: the number of losses in each group, for grouped data (the last boundary may be `math.inf`).

Returns the `fits` table (`distribution`, `parameters`, `n_parameters`, `log_likelihood`, `aic`,
`delta_aic`, `bic`, and `ks`, `ad` for individual losses or `chi_square`, `p_value` for grouped
losses); `values["best"]`, `values["params"]` (every fit), `values["close"]` (fits within 2 AIC).

Matches: `MASS::fitdistr` (no truncation or censoring), a direct `optim` of the same truncated,
censored or grouped likelihood (KPW chapter 13; `actuar::dental` and `actuar::gdental`), `ks.test`, and
the Anderson-Darling integral of KPW section 16.4.

### `coverage(dist, params=None, *, deductible=0, limit=inf, coinsurance=1, inflation=0, franchise=False)`

Expected payment per loss and per payment, their variances, the chance of a payment, the loss
elimination ratio (`values["ler"]`) and the limited expected values E[min(X, d)] and E[min(X, u)].

- `dist`: a distribution name with `params`, or a `fit_losses` result (its best fit).
- `limit`: the maximum covered loss u; the most paid is coinsurance x (u - d).
- `inflation`: growth of every loss before the policy applies (0.05 = 5%).

Matches: `actuar::levexp`, `levgamma`, `levlnorm`, `levweibull`, `levpareto`, `levllogis`, and
`actuar::coverage` integrated numerically (KPW Theorems 8.7 and 8.8).

### `aggregate_loss(frequency="poisson", frequency_params=None, severity="gamma", severity_params=None, *, method="panjer", step=None, discretization="unbiased", levels=(0.9, 0.95, 0.99, 0.995), retention=None, n=100000, seed=20270101)`

The distribution of the total S = X1 + ... + XN.

- `frequency`: `"poisson"` (`{"lambda": ...}`), `"negbin"` (`{"size": r, "prob": p}` or
  `{"size": r, "mean": m}`) or `"binomial"` (`{"size": m, "prob": p}`).
- `severity`: a distribution name with `severity_params`, or a `fit_losses` result.
- `method`: `"panjer"` (recursion on a discretised severity) or `"simulation"`.
- `discretization`: `"unbiased"` (keeps the mean) or `"rounding"`.
- `retention`: stop-loss retentions d for E[(S - d)+].

Returns `values["mean"]`, `values["variance"]` (exact), `values["var"]`, `values["tvar"]`,
`values["stop_loss"]`; tables `moments`, `risk`, `stop_loss`.

Matches: `actuar::discretize` + `actuar::aggregateDist(method = "recursive")` with `VaR()` and `CTE()`.

## `plainmetrics.risk_theory`

### `risk_measures(losses_or_dist, params=None, *, levels=(0.9, 0.95, 0.99, 0.995))`

VaR (the smallest x with F(x) >= p) and TVaR (E[X | X > VaR]) at each level.

- `losses_or_dist`: losses (at least 10), a distribution name with `params`, a `fit_losses` result,
  or an `aggregate_loss` result.

Matches: R's `quantile(type = 1)` for data; closed forms checked by `integrate()`; `actuar::VaR` and
`actuar::CTE` on an `aggregateDist`.

### `copula_sum(x=None, y=None, *, family="gaussian", marginals=None, tau=None, df=4, levels=(0.95, 0.99), n=100000, seed=20270101)`

VaR and TVaR of X + Y under independence, the chosen copula, and perfect dependence (comonotonic).

- `x`, `y`: paired losses (or a two-column DataFrame as `x`); used for Kendall's tau and, without
  `marginals`, as each risk's distribution.
- `family`: `"gaussian"`, `"t"`, `"clayton"`, `"gumbel"` or `"frank"`.
- `marginals`: two `fit_losses` results or two pairs such as `("gamma", {"shape": 2, "scale": 1000})`.
- `tau`: Kendall's tau to use instead of estimating it.

Returns tables `totals` and `copula` (tau, theta, tail dependence); `values["var_copula"]`,
`values["var_independent"]`, `values["var_comonotonic"]`.

Matches: `cor(method = "kendall")`; tau-theta relations of Nelsen (Frank by the Debye integral);
an R simulation of the Gaussian and Clayton copula sums.

### `ruin_probability(claims="exponential", params=None, *, loading=0.2, initial_surplus=0, rate=1, horizon=None, n=10000, seed=20270101)`

The chance that the surplus u + c t - (claims so far) ever drops below zero, with premiums
c = (1 + loading) x rate x mean claim.

- `claims`: a distribution name with `params`, or a `fit_losses` result.
- `initial_surplus`: one value or up to 200.
- `horizon`: a time limit for a simulation of ruin before that time.

Returns `values["adjustment_coefficient"]` (None for heavy tails) and the `ruin` table with the
Lundberg bound exp(-R u), the exact probability (exponential and whole-number-shape gamma claims)
and, with a horizon, the simulated probability and its standard error.

Matches: `actuar::adjCoef` and `actuar::ruin`.
