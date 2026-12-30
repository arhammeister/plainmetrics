# plainmetrics

plainmetrics runs the standard econometrics tests and explains each result
in plain English: what the test checks, the verdict, what it means for your
analysis, and what to do next.

It is meant for students learning econometrics, teachers who want output
their class can read, and applied researchers who want a quick, honest
check of a model. The statistics come from
[statsmodels](https://www.statsmodels.org/); plainmetrics adds the
explanation layer on top.

```python
import plainmetrics as pm

print(pm.diagnose(model))
```

- New here? Start with [Getting started](getting-started.md).
- Want to know what each part of the output means? See
  [Reading a result](reading-results.md).
- Looking for one test? Pick it from the Tests section.
