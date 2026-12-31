# How-to: time series, dynamic panels, systems, filters and efficiency

Short recipes. Each assumes `import plainmetrics as pm`, `import numpy as np`
and `import pandas as pd`. The full list of options is in the
[reference](../reference/time-series-panels.md).

## Read any time series fit

```python
print(pm.explain(model))            # ARIMA, SARIMAX, VAR, VECM, ARDL, UECM, arch, Markov switching
print(pm.explain(model).summary(language="id"))  # in Bahasa Indonesia
pm.model_kind(model)                # "arima", "var", "vecm", "ardl", "garch", "markov", ...
```

Models fitted on plain NumPy arrays work too; the terms are then named
`y`, `x0`, `ar.L1` and so on.

## Choose the lag length of a VAR

The VAR report says which lag length AIC, BIC and HQIC would pick. To see the
full table:

```python
from statsmodels.tsa.api import VAR

print(VAR(data).select_order(8).summary())
```

## Test one Granger causality in a VAR

```python
r = pm.var_granger(var, effect="realcons", cause="realgdp")
print(r)          # F test, with "helps_predict" in r.details
```

`pm.explain(var)` already runs every pair.

## Run the checks one by one

```python
pm.stability(model)                 # roots: ARIMA (incl. seasonal), VAR, VECM, ARDL
pm.portmanteau(var, lags=10)        # system Ljung-Box, small-sample adjusted
pm.var_normality(var)               # multivariate Jarque-Bera
pm.coint_rank(vecm, alpha=0.05)     # Johansen trace test against the rank you used
pm.bounds_test(ardl_or_uecm, case=3)  # Pesaran-Shin-Smith; case 1 to 5
pm.ljung_box(arima, lags=24, model_df=2)  # degrees of freedom used by the ARMA terms
pm.arch_lm(model_or_series, lags=12)
pm.mcleod_li(garch, lags=10)        # leftover clustering after a GARCH
pm.sign_bias(garch)                 # Engle-Ng: do good and bad news differ?
pm.garch_persistence(garch)         # persistence, half-life, long-run volatility
pm.regime_clarity(markov)           # regime classification measure (0 to 100)
```

## Check a SUR or 3SLS system

```python
pm.equation_independence(sur)       # Breusch-Pagan LM test of the error correlations
```

If the errors are not related, plain OLS per equation is just as good.

## Use LIML instead of 2SLS

```python
from linearmodels.iv import IVLIML

liml = IVLIML.from_formula("y ~ 1 + x1 + [x2 ~ z1 + z2]", data).fit()
print(pm.explain(liml))   # reports kappa, plus the usual IV checks
```

## First-difference panels

```python
from linearmodels.panel import FirstDifferenceOLS

fd = FirstDifferenceOLS.from_formula("inv ~ value + capital", panel).fit()
print(pm.explain(fd))
pm.fd_serial_correlation(fd)       # Wooldridge's test: is first differencing the right choice?
```

## Arellano-Bond difference GMM

```python
ab = pm.arellano_bond(
    data, "lemp", {"lwage": [0, 1], "lcapital": [0]},   # variable -> lags to use
    entity="firm", time="year",
    y_lags=2,              # or a list such as [1, 2]
    gmm_lags=(2, None),    # (2, 4) limits the instruments
    two_step=True,         # Windmeijer-corrected standard errors
    time_effects=True,     # period dummies
)
print(pm.explain(ab))
pm.ab_ar_test(ab, order=2)
pm.overid_test(ab)         # Sargan (one-step) or Hansen (two-step)
pm.instrument_count(ab)
```

## Filters: trend, cycle and season

```python
pm.hp_filter(y, freq="quarterly")             # lambda by frequency (annual 6.25, quarterly 1600, monthly 129600)
pm.hp_filter(y, lamb=1600, one_sided=True)    # real-time (one-sided) version
pm.hamilton_filter(y, h=8, p=4)               # Hamilton (2018)
pm.bk_filter(y, low=6, high=32, K=12)          # Baxter-King
pm.cf_filter(y, low=6, high=32, drift=True)    # Christiano-Fitzgerald
pm.butterworth(y, low=6, high=32, order=4)     # zero-phase Butterworth band pass
pm.beveridge_nelson(y, p=2)                    # BN trend-cycle from an AR(p) in differences
pm.stl(y, period=12, robust=True)              # robust to outliers
pm.classical_decompose(y, period=12, multiplicative=True)
pm.moving_average(y, window=12, centered=True)
pm.exp_smoothing(y, trend="add", seasonal="mul", period=12, damped=True)  # Holt-Winters
pm.ets(y, error="mul", trend="add", seasonal="mul", period=12)
pm.kalman(y, level="local linear trend", seasonal=12, cycle=True, smoothed=True)
```

Each returns a `FilterResult`. `print()` says what it keeps, what it
removes, when to use it and its caution. `.trend`, `.cycle`, `.to_frame()`
and `.plot()` give the parts. `.explain(language="id")` gives the text in
Bahasa Indonesia.

## Efficiency: DEA and stochastic frontiers

```python
pm.dea(inputs, outputs, rts="vrs", orientation="output")   # rts: crs, vrs, drs, irs
f = pm.sfa(np.log(y), np.log(X), dist="exponential")       # or "half-normal"
f = pm.sfa(np.log(cost), np.log(X), cost=True)             # cost frontier
print(pm.explain(f))
f.efficiency             # Battese-Coelli scores, f.efficiency_jlms for JLMS
```

## Nonlinear least squares

```python
def michaelis(conc, Vm, K):
    return Vm * conc / (K + conc)

m = pm.nls(michaelis, df["conc"], df["rate"], start={"Vm": 200, "K": 0.05})
print(pm.explain(m))      # parameters with intervals, runs test, normality
```

`func` must be a Python function: plainmetrics never evaluates formula
strings, for safety.

## Decide what to do

```python
print(pm.advise(model))
```

works for every model on this page.
