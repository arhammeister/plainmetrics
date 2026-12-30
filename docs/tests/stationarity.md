# Stationarity: ADF and KPSS

```python
pm.adf(series, trend="c", alpha=0.05, maxlag=None)
pm.kpss(series, trend="c", alpha=0.05)
pm.stationarity(series, trend="c", alpha=0.05)   # both together
```

**Question:** does the series wander with no fixed level (a unit root), or
keep returning to a steady level (stationary)?

| Test | Null hypothesis | Small p-value means |
|---|---|---|
| ADF | the series wanders (unit root) | stationary |
| KPSS | the series is stationary | wanders |

Because the two tests start from opposite ends, running both is safer.
`stationarity()` runs both and adds a combined reading in `report.notes[0]`:

| ADF | KPSS | Reading |
|---|---|---|
| stationary | stationary | stationary; use it in levels |
| wanders | wanders | unit root; use differences or test cointegration |
| stationary | wanders | tests disagree; often a trend or a break |
| wanders | stationary | neither is sure; series may be too short |

**`trend`:** use `"c"` for a series that moves around a fixed level, `"ct"`
for one that moves around a straight-line trend.

**KPSS p-values** come from a table that only covers 0.01 to 0.10. Outside
that range the verdict says "at most 0.01" or "at least 0.10", and
`result.details["p_value_bound"]` is `"smaller"` or `"larger"`.
