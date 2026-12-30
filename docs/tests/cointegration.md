# Cointegration: Engle-Granger and Johansen

```python
pm.engle_granger(y, x, trend="c", alpha=0.05)
pm.johansen(data, det_order=0, k_ar_diff=1, alpha=0.05)
```

**Question:** do series that each wander still keep a stable long-run link?

Check first that each series wanders on its own, with `pm.stationarity()`.

**Engle-Granger** regresses `y` on `x` and tests whether the leftover gap
is stationary. Null hypothesis: no cointegration. The answer can change
depending on which series you call `y`.

**Johansen** works on two or more series at once and counts how many
long-run links there are (the cointegration rank). It compares statistics
with tabulated critical values, so `alpha` must be 0.10, 0.05 or 0.01.
The rank from the trace test is in `result.details["rank"]`; if the maximum
eigenvalue test disagrees, the explanation says so.

- `det_order=0` (a constant) suits series that drift up or down over time.
  For series with no drift it can find one link too many.
- If it finds as many links as there are series, the series are probably
  stationary on their own, and the explanation suggests checking that.

**If links are found:** model short-run changes with an error correction
model, for example `statsmodels.tsa.vector_ar.vecm.VECM(data, coint_rank=r)`.

**If none are found:** a regression of these series in levels may be
spurious. Work with differences instead.
