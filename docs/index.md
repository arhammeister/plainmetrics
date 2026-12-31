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

- New here? The [5-minute quick start](tutorials/quick-start.md) needs no coding; then [Getting started](getting-started.md).
- Want to know what each part of the output means? See
  [Reading a result](reading-results.md).
- Checks disagree and you are not sure what to do? See
  [Decide what to do when checks disagree](how-to/advise.md).
- Looking for one test? Pick it from the Reference section.
- Docs are in four parts: a tutorial (Getting started), how-to recipes,
  reference, and explanations of why things work the way they do.
