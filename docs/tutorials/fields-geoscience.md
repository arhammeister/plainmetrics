# Tutorial: engineering fields, geology and geophysics in 15 minutes

This tutorial walks through five short jobs with the sample data that ships with plainmetrics. Each job is
one call. Every result prints a plain explanation and says what to do next.

```python
import plainmetrics as pm

pm.language("en")        # or "id" for Bahasa Indonesia, or "both"
```

All the sample files here are **made up** (simulated), so you can use them freely. `pm.datasets.describe(name)`
tells you how each one was made.

## 1. How big is the 100-year rainfall? (civil and water engineering)

```python
rain = pm.datasets.load("annual_max_rain")     # largest one-day rain of each year, 60 years
report = pm.flood_frequency(rain["rain_mm"], unit="mm")
print(report)
report.plot()
```

You get a table of **design values**: the rain you should expect about once in 10, 50 or 100 years, each with a
range. A 100-year rain is not "once every 100 years on the dot". It has a 1% chance in any year.

## 2. Where is the gold? (mining and geostatistics)

```python
ore = pm.datasets.load("ore_grades")            # 150 drill holes with x, y and grade
v = pm.variogram(ore, "grade")                  # how fast grades stop looking alike with distance
model = pm.fit_variogram(v)
print(model)
est = pm.krige(ore, "grade", model=model)      # a grid of estimates with their variance
est.plot()
print(pm.compare_interpolators(ore, "grade"))   # kriging or inverse distance: which predicts better?
```

Kriging gives each estimate **and** how unsure it is. Far from any drill hole the variance is large: drill there
next if you need a better map.

## 3. Is this rock layer worth producing? (petroleum)

```python
logs = pm.datasets.load("well_log")             # depth, gamma ray, density, sonic, resistivity
print(pm.well_log(logs))
```

The report finds the **net pay**: the metres of clean, porous rock holding mostly oil or gas. In this sample a
gas sand about 25 m thick shows up between 1560 m and 1585 m.

## 4. Which way do the cracks run? (structural geology)

```python
joints = pm.datasets.load("joint_orientations")
j1 = joints[joints["set"] == "J1"]
report = pm.orientation_stats(j1["strike"], j1["dip"])
print(report)
report.plot()                                   # a stereonet
```

You get the mean plane, a 95% cone around it (alpha95) and whether the planes form a cluster or a girdle (a
band, as around a fold axis).

## 5. How often do earthquakes of each size come? (seismology and hazards)

```python
quakes = pm.datasets.load("earthquake_catalogue")
print(pm.b_value(quakes["magnitude"], years=10))
after = quakes[quakes["aftershock"] == 1]["time_day"] - 2000
print(pm.omori(after, end=365))                 # how fast aftershocks die away
print(pm.recurrence(return_period=475, window=50))
```

A b value near 1 means each step of one magnitude is about ten times rarer. The recurrence line turns a
return period into a chance over a building's life: 475 years means about a 10% chance in 50 years.

## Where next

- [How-to recipes](../how-to/fields-geoscience.md) for each field, from fatigue cracks to satellites.
- [Reference](../reference/fields-geoscience.md): every function, its inputs and what its numbers match.
- [In plain words](../explanation/fields-geoscience.md): what kriging, return periods, spectra and FORM mean.
- [Bahasa Indonesia](../id/teknik-dan-geosains.md).
