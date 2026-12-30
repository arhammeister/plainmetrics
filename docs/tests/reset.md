# Functional form: Ramsey RESET

```python
pm.reset(model, power=3, alpha=0.05)
```

**Question:** does a straight-line model miss curves or interactions?

**Null hypothesis:** the model's form is right. The test adds powers of the
fitted values (squares, and cubes with `power=3`) and checks whether they
add anything (F test).

plainmetrics standardises the fitted values before taking powers. The span
of the extra columns is the same, so the F statistic matches the textbook
test, but it stays accurate when y is large. (On the Longley data, cubes of
fitted values near 70,000 make the unscaled calculation unreliable.)

**If a problem is found:** try squared terms (`I(x**2)`), logs, or
interactions (`x1:x2`), guided by theory and a residual plot. RESET tells
you something is missing, not what.
