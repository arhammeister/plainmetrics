# Tutorial: time series, dynamic panels, systems, filters and efficiency

This tutorial walks through the models added in 0.4.0 for data that move over
time, panels where the past matters, groups of equations, trends and cycles,
and efficiency. Each step is one fit and one call. The data files ship with the
tests, so you can follow along.

```python
import numpy as np
import pandas as pd
import plainmetrics as pm

base = "https://raw.githubusercontent.com/arhammeister/plainmetrics/main/tests/data/"
```

You fit models with statsmodels, linearmodels or arch as usual. plainmetrics
reads the fit: what the model is, what each number means in plain words, how
well it fits, the checks that suit that model, and what to do next.

## 1. Forecast one series (ARIMA and SARIMA)

```python
from statsmodels.tsa.arima.model import ARIMA

air = pd.read_csv(base + "airpassengers.csv")["passengers"]
air.index = pd.period_range("1949-01", periods=len(air), freq="M")
airline = ARIMA(np.log(air), order=(0, 1, 1), seasonal_order=(0, 1, 1, 12)).fit()
print(pm.explain(airline))
```

You get each coefficient in words ("this month's surprise carries over
like this"), the forecast for the next periods with an interval, and four
checks: Ljung-Box (with the degrees of freedom the model used up), normality,
ARCH and the stability check, which looks at the roots of the model.
The first 13 residuals come from starting up the differencing, so they are
left out of the checks.

## 2. Several series that affect each other (VAR, VECM)

```python
from statsmodels.tsa.api import VAR

macro = pd.read_csv(base + "macro_growth.csv")
var = VAR(macro).fit(2)
print(pm.explain(var))
```

The report reads all 18 coefficients, then adds Granger causality (does one
series help predict another?), the impulse responses (what happens to each
series after a shock to another) and the forecast error variance
decomposition (which shocks drive each series). Its checks are the
portmanteau test, normality of the errors and stability.

When the series wander but move together in the long run, use a VECM:

```python
from statsmodels.tsa.vector_ar.vecm import VECM

dk = pd.read_csv(base + "denmark.csv")[["LRM", "LRY", "IBO", "IDE"]]
vecm = VECM(dk, k_ar_diff=1, coint_rank=1, deterministic="ci").fit()
print(pm.explain(vecm))
```

It reads the long-run link, how fast each series returns to it, and checks
whether the data back the number of links you chose (the Johansen trace test).
On these Danish data the trace statistic for "no link" is 52.71, just under
the 5% critical value of 53.12, so the check is flagged at 5%. At 10%
(`pm.coint_rank(vecm, alpha=0.10)`) it finds one link, as Johansen and
Juselius (1990) did.

## 3. Long-run effects of one predictor (ARDL and the bounds test)

```python
from statsmodels.tsa.ardl import ARDL

ardl = ARDL(macro["realcons"], 2, macro[["realgdp"]], 2).fit()
print(pm.explain(ardl))
```

The report gives the short-run effects, the long-run effect with its
confidence interval, the speed of adjustment, and the Pesaran-Shin-Smith
bounds test. The bounds test works whether the predictors are steady or
wander.

## 4. Volatility (GARCH) and regimes (Markov switching)

```python
from arch import arch_model  # pip install arch

returns = pd.read_csv(base + "dem2gbp.csv")["DEM2GBP"]
garch = arch_model(returns, mean="Constant", vol="GARCH", p=1, q=1).fit(disp="off")
print(pm.explain(garch))
```

You read how much of today's volatility comes from yesterday's shock and
how long bursts last (persistence and half-life). The checks look for
leftover clustering (McLeod-Li and ARCH tests on the standardised errors)
and asymmetry (the Engle-Ng sign bias test).

```python
import statsmodels.api as sm

ff = pd.read_csv(base + "fedfunds.csv")["fedfunds"]
markov = sm.tsa.MarkovRegression(ff, k_regimes=2, switching_variance=True).fit()
print(pm.explain(markov))
```

The report names each regime, how long it lasts on average and how clearly
the data separate the regimes.

## 5. Trends, cycles and seasons (filters)

Each filter is one call and returns a table you can plot:

```python
gdp = pd.read_csv(base + "macro_lgdp.csv")["lgdp"]

hp = pm.hp_filter(gdp, freq="quarterly")       # lambda 1600
print(hp)                                       # what it keeps, what it removes, when to use it
hp.plot()

print(pm.hamilton_filter(gdp, freq="quarterly"))  # Hamilton (2018) regression filter
print(pm.bk_filter(gdp))                        # Baxter-King band pass (6 to 32 quarters)
print(pm.stl(np.log(air), period=12))           # season, trend and remainder
print(pm.kalman(pd.read_csv(base + "nile.csv")["flow"]))  # local level model
```

## 6. Panels where the past matters (Arellano-Bond GMM)

```python
emp = pd.read_csv(base + "emplUK.csv")
for c in ("emp", "wage", "capital", "output"):
    emp["l" + c] = np.log(emp[c])

ab = pm.arellano_bond(
    emp, "lemp", {"lwage": [0, 1], "lcapital": [0], "loutput": [0, 1]},
    entity="firm", time="year", y_lags=2,
)
print(pm.explain(ab))
```

The checks are the Arellano-Bond tests for order 1 and order 2
correlation, the Sargan and Hansen tests of the instruments, and a count of
instruments against firms. These numbers match R's `plm::pgmm` exactly.

## 7. Groups of equations (SUR, 3SLS) and first differences

```python
from linearmodels.system import SUR

kmenta = pd.read_csv(base + "kmenta.csv")
sur = SUR.from_formula(
    {"demand": "consump ~ 1 + price + income", "supply": "consump ~ 1 + price + farmPrice + trend"},
    kmenta,
).fit(cov_type="unadjusted")
print(pm.explain(sur))
```

The Breusch-Pagan LM test says whether the equations' errors are related. If
they are not, estimating the equations together gains nothing.

## 8. Efficiency (DEA, SFA) and curves (NLS)

```python
h = pd.read_csv(base + "hospitals.csv").set_index("unit")
print(pm.dea(h[["doctors", "nurses"]], h[["outpatients", "inpatients"]], rts="vrs"))

s = pd.read_csv(base + "sfa_sim.csv")
print(pm.explain(pm.sfa(s["lny"], s[["lnk", "lnl"]])))

p = pd.read_csv(base + "puromycin.csv").query("state == 'treated'")
mm = pm.nls(lambda conc, Vm, K: Vm * conc / (K + conc), p["conc"], p["rate"], {"Vm": 200, "K": 0.05})
print(pm.explain(mm))
```

## 9. What to do next

Every report ends with a next step. When several checks speak at once, ask
the advisor to weigh them:

```python
print(pm.advise(garch))
```

It explains the options (A, B, C...), when each fits, what each gains and
costs, which one suits your data, and the source of the advice. Add
`language="id"` to any `summary()` for Bahasa Indonesia.
